"""Unsigned turns on ordered edges and their endpoint derivatives."""

import numpy as np
import taichi_forge as ti

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def test_turning_angle_exports():
    from taichi_forge.geometry._differential import rod

    assert ti.geometry.turning_angle is ti.geometry.curve.turning_angle is rod.turning_angle


def _reference(points):
    e, f = np.diff(points, axis=0)
    angle = np.arctan2(np.linalg.norm(np.cross(e, f)), e @ f)
    return np.r_[angle, e / np.linalg.norm(e) - f / np.linalg.norm(f)]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_turning_angle():
    x = ti.Vector.field(3, ti.f32, shape=3)
    dx = ti.Vector.field(3, ti.f32, shape=3)

    @ti.kernel
    def query() -> ti.types.vector(10, ti.f32):
        h = ti.geometry.turning_angle(x[0], x[1], x[2])
        da, dc = dx[0] - dx[1], dx[2] - dx[1]
        d_angle = h.g0.dot(da) + h.g2.dot(dc)
        d_chord = h.d0 @ da + h.d2 @ dc
        return ti.Vector([
            h.angle, h.chord.x, h.chord.y, h.chord.z,
            d_angle, d_chord.x, d_chord.y, d_chord.z,
            ti.cast(h.valid, ti.f32), ti.cast(h.smooth, ti.f32),
        ])

    direction = np.array([[-0.5, 1.1, 0.7], [0.2, -1.3, 0.5], [0.4, 0.8, 0.6]], "f")
    dx.from_numpy(direction)
    for sign in (-1, 1):
        points = np.array([[-1, 0, 0], [0, 0, 0], [sign, 0, 0]], "f")
        x.from_numpy(points)
        h = np.array(query())
        np.testing.assert_array_equal(h[8:], (1, 0))
        np.testing.assert_allclose(h[:4], _reference(points.astype(float)), atol=3e-7)
        d_chord = 2 * direction[1] - direction[0] - direction[2]
        d_chord[0] = 0
        np.testing.assert_allclose(h[5:8], d_chord, atol=4e-7)
        for slope in (1e-5, 2e-4, 0.55):
            points[2, 1] = slope
            x.from_numpy(points)
            h = np.array(query())
            np.testing.assert_array_equal(h[8:], (1, 1))
            base = points.astype(float)
            np.testing.assert_allclose(h[:4], _reference(base), atol=3e-7)
            step = 1e-8 * direction.astype(float)
            derivative = (_reference(base + step) - _reference(base - step)) / 2e-8
            np.testing.assert_allclose(h[4:8], derivative, atol=6e-6)
    x.fill(0)
    np.testing.assert_array_equal(np.array(query())[8:], (0, 0))


def _vector_reference(p):
    e, f = np.diff(p, axis=0)
    theta = np.arctan2(np.linalg.norm(np.cross(e, f)), e @ f)
    q = e / np.linalg.norm(e) - f / np.linalg.norm(f)
    return np.r_[theta, q * (theta / np.linalg.norm(q) if theta else 1.)]


def _check_turning_vector():
    @ti.kernel
    def evaluate(a: ti.math.vec3, b: ti.math.vec3, c: ti.math.vec3,
                 da: ti.math.vec3, db: ti.math.vec3, dc: ti.math.vec3,
                 seed: ti.math.vec3) -> ti.types.vector(26, ti.f32):
        h = ti.geometry.curve.turning_angle(a, b, c)
        r = ti.geometry.curve.turning_vector(h)
        dr = ti.geometry.curve.turning_vector_jvp(r, da, db, dc)
        ga, gb, gc = ti.geometry.curve.turning_vector_vjp(r, seed)
        dh = h.g0.dot(da - db) + h.g2.dot(dc - db)
        return ti.Vector([
            h.angle, r.value.x, r.value.y, r.value.z, dh, dr.x, dr.y, dr.z,
            ga.x, ga.y, ga.z, gb.x, gb.y, gb.z, gc.x, gc.y, gc.z,
            ti.cast(r.valid, ti.f32), ti.cast(h.smooth, ti.f32), ti.cast(r.smooth, ti.f32),
            h.length0, h.length1, h.u.x, h.u.y, h.v.x, h.v.y,
        ])

    seed = np.array([.25, -.75, 1.5])
    dx = np.array([[.5, .5, -.125], [-.5, .75, 0.], [.25, -.25, .5]])
    maximum = np.zeros(4)

    def sample(p, direction=dx, weight=seed):
        x = np.asarray(p, dtype="f")
        d = np.asarray(direction, dtype="f")
        w = np.asarray(weight, dtype="f")
        result = np.asarray(evaluate(*x, *d, w), dtype=float)
        if result[19]:
            lhs = result[5:8] @ w
            rhs = result[8:17] @ d.ravel()
            bound = np.linalg.norm(result[8:17]) * np.linalg.norm(d)
            assert abs(lhs - rhs) <= 6.e-6 * max(1., bound)
        return result

    # Cover both sides of the scalar guard and of the angle-vector series.
    transition = np.tan(2 * np.arcsin(1. / 128))
    slopes = (0., 5.e-7, 9.e-7, 1.1e-6, 2.e-6, 1.e-5, 1.e-4, 3.e-4, 1.e-3,
              transition * (1 - 1.e-5), transition * (1 + 1.e-5))
    for length in (1., .05):
        for slope in slopes:
            for sign in (-1, 1):
                for orientation in (-1, 1):
                    p = length * np.array([[-1, 0, 0], [0, 0, 0], [orientation, sign * slope, 0]])
                    x = p.astype("f").astype(float)
                    got = sample(x)
                    ref = _vector_reference(x)
                    smooth = slope > 1.e-6
                    np.testing.assert_array_equal(got[17:20], [1, smooth, smooth or orientation == 1])
                    delta = abs(got[:4] - ref)
                    maximum[:2] = np.maximum(maximum[:2], [delta[0], max(delta[1:])])
                    small = orientation == 1 and slope < .002
                    assert delta.max() <= (2.e-10 + 5.e-6 * ref[0] if small else 2.e-6)
                    if slope:
                        assert got[0] > 0.
                    edges = np.diff(x, axis=0)
                    lengths = np.linalg.norm(edges, axis=1)
                    np.testing.assert_allclose(got[20:22], lengths, rtol=3.e-6, atol=0.)
                    np.testing.assert_allclose(got[22:], (edges[:, :2] / lengths[:, None]).ravel(),
                                               rtol=3.e-6, atol=3.e-7)
                    # The one-sided limit of the scalar derivative is not the
                    # vector differential. Keep samples on the same branch.
                    if got[19]:
                        for rel in (2.e-5, 5.e-6):
                            eps = length * min(rel, slope * .002 if smooth else rel)
                            step = eps * dx
                            fd = (_vector_reference(x + step) - _vector_reference(x - step)) / (2 * eps)
                            start = 0 if smooth else 1
                            np.testing.assert_allclose(length * got[4+start:8], length * fd[start:],
                                                       rtol=2.e-5, atol=2.e-5)

    # Build the full differential by columns and independently by rows.
    for l0, l1, t in ((1., 1., [1, 0, 0]), (.05, .05, [1, 0, 0]), (.25, .75, [1, 2, -2])):
        t = np.asarray(t) / np.linalg.norm(t)
        x = np.array([-l0 * t, np.zeros(3), l1 * t])
        J = np.stack([sample(x, d.reshape(3, 3))[5:8] for d in np.eye(9)], axis=1)
        JT = np.stack([sample(x, weight=w)[8:17] for w in np.eye(3)])
        ref = np.kron([-1/l0, 1/l0 + 1/l1, -1/l1], np.eye(3) - np.outer(t, t))
        for actual in (J, JT):
            np.testing.assert_allclose(l0 * actual, l0 * ref, atol=4.e-6, rtol=0.)
        for axis in np.eye(3):
            for mode in (np.tile(axis, (3, 1)), np.cross(axis, x)):
                np.testing.assert_allclose(l0 * J @ mode.ravel(), 0., atol=4.e-6)
        if l0 == l1:
            K = l0**2 * (J.T @ J)
            for j in (1, 2):
                block = K[j::3, j::3]
                np.testing.assert_allclose(block, np.outer([1, -2, 1], [1, -2, 1]),
                                           rtol=8.e-6, atol=5.e-6)
                B, expected = (1., 1.) if l0 == 1. else (.25, 2000.)
                np.testing.assert_allclose(B * block[2, 2] / l0**3, expected, rtol=8.e-6)

    rotation = np.array([[.6, -.64, .48], [.8, .48, -.36], [0., .6, .8]])
    p = np.array([[-1., .25, -.75], [.125, -.5, .5], [.75, -.25, 1.25]])
    for R in (np.eye(3), rotation):
        for scale in (.05, 1., 8.):
            x = (scale * (p @ R.T)).astype("f").astype(float)
            d = (scale * (dx @ R.T)).astype("f").astype(float)
            got = sample(x, d)
            np.testing.assert_allclose(got[:4], _vector_reference(x), rtol=0., atol=2.e-6)
            np.testing.assert_allclose(sample(x[::-1].copy(), d[::-1].copy())[:8], got[:8], atol=2.e-6)
            for eps in (1.e-4, 1.e-5, 1.e-6):
                fd = (_vector_reference(x + eps*d) - _vector_reference(x - eps*d)) / (2*eps)
                err = abs(got[4:8] - fd)
                maximum[2:] = np.maximum(maximum[2:], [err[0], max(err[1:])])
                np.testing.assert_allclose(got[4:8], fd, atol=2.e-5, rtol=2.e-5)

    for n in (8, 32, 128, 512):
        t = 2 * np.pi / n
        x = np.array([[np.cos(t), -np.sin(t), 0], [1., 0., 0.], [np.cos(t), np.sin(t), 0.]])
        got = sample(x)
        np.testing.assert_allclose(got[:4], _vector_reference(x.astype("f").astype(float)), atol=4.e-6)
        # Quantization of the sagitta in x propagates as O(eps / t).
        assert abs(got[0] - t) < 2 * np.finfo("f").eps / t

    for bad in (0., 1.e-11, np.nan, np.inf, 1.e30):
        x = [[-1., 0., 0.], [0., 0., 0.], [bad, 0., 0.]]
        np.testing.assert_array_equal(sample(x)[17:20], 0., err_msg=repr(bad))

    @ti.kernel
    def cached(u: ti.math.vec3, v: ti.math.vec3, left: ti.f32, right: ti.f32) -> ti.types.vector(9, ti.f32):
        h = ti.geometry.curve.turning_angle_from_tangents(u, v, left, right)
        r = ti.geometry.curve.turning_vector(h)
        dr = ti.geometry.curve.turning_vector_jvp(r, ti.math.vec3(0.), ti.math.vec3(1.), ti.math.vec3(0.))
        return ti.Vector([h.angle, r.value.x, r.value.y, r.value.z, dr.x, dr.y, dr.z,
                          ti.cast(r.valid, ti.f32), ti.cast(r.smooth, ti.f32)])

    for tangents in (np.array([[1., 0., 0.], [1., 0., 0.]]),
                     np.array([[.6, .8, 0.], [0., .6, -.8]])):
        u, v = tangents
        y = np.array(cached(u, v, .25, .75))
        ref = sample([-.25*u, np.zeros(3), .75*v], np.array([[0.]*3, [1.]*3, [0.]*3]))
        np.testing.assert_allclose(y, ref[[0, 1, 2, 3, 5, 6, 7, 17, 19]], atol=2.e-6)
    for value in (np.nan, np.inf, 0., -1., 1.e-11, 1.e30):
        assert cached([1., 0., 0.], [0., 1., 0.], 1., value)[7] == 0.
    for value in (np.nan, np.inf, 0., .9, 1.e30):
        assert cached([value, 0., 0.], [0., 1., 0.], 1., 1.)[7] == 0.
    print("turn errors (angle, vector, angle rate, vector rate)", ti.cfg.arch, ti.cfg.fast_math, maximum)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_turning_vector_strict():
    _check_turning_vector()


@test_utils.test(arch=ARCHS)
def test_turning_vector_default():
    _check_turning_vector()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_shared_curve_segments():
    # Adjacent turns share the interior segments. One invalid edge should
    # affect exactly the two incident turns, including on graph replay.
    n = 37
    x = ti.Vector.field(3, ti.f32, shape=n)
    tangents = ti.Vector.field(3, ti.f32, shape=n-1)
    lengths = ti.field(ti.f32, shape=n-1)
    out = ti.Vector.field(4, ti.f32, shape=n-2)

    @ti.kernel
    def evaluate():
        for i in lengths:
            edge = ti.geometry.curve.segment(x[i], x[i+1])
            lengths[i] = ti.select(edge.valid, edge.length, 0.)
            tangents[i] = edge.tangent
        for i in out:
            h = ti.geometry.curve.turning_angle_from_tangents(
                tangents[i], tangents[i+1], lengths[i], lengths[i+1])
            r = ti.geometry.curve.turning_vector(h)
            out[i] = ti.Vector([r.value.x, r.value.y, r.value.z, ti.cast(r.valid, ti.f32)])

    builder = ti.graph.GraphBuilder()
    builder.dispatch(evaluate)
    graph = builder.compile()
    t = np.arange(n)**1.2 * .125
    points = np.stack([np.cos(t), np.sin(t), np.sin(.3*t)], axis=1).astype("f")
    for collapsed in (False, True, False):
        p = points.copy()
        if collapsed:
            p[9] = p[8]
        x.from_numpy(p)
        graph.run({})
        result = out.to_numpy()
        for i, turn in enumerate(result):
            valid = not collapsed or i not in (7, 8)
            assert turn[3] == valid
            if valid:
                ref = _vector_reference(p[i:i+3].astype(float))
                np.testing.assert_allclose(turn[:3], ref[1:], atol=4.e-6, rtol=0.)
