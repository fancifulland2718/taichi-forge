import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._differential.hinge import BOUNDARY, COLLAPSED, NONMANIFOLD, OK, SINGULAR, WINDING, HingeTable, face, face_jvp, face_vjp, hinge, hinge_jvp, scatter_hinge
from taichi_forge.geometry import SurfaceData

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def oracle(p, rest):
    a, b, c, d = p.astype(float)
    e = b - a
    n = np.array([np.cross(e, c - a), np.cross(-e, d - b)])
    lengths = np.linalg.norm(n, axis=1)
    u, v = n / lengths[:, None]
    theta = np.arctan2(e @ np.cross(u, v) / np.linalg.norm(e), u @ v)
    rel = np.angle(np.exp(1j * (theta - rest)))
    return np.r_[lengths[0] / 2, u, np.sin(theta), np.cos(theta), theta, rel]


def fold(phi):
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -np.cos(phi), -np.sin(phi)]], "f")


@test_utils.test(arch=ARCHS, fast_math=False)
def test_orientation_and_cuts():
    x = ti.Vector.field(3, ti.f32, shape=4)

    @ti.kernel
    def probe(rest: ti.f32) -> ti.types.vector(9, ti.f32):
        h = hinge(x[0], x[1], x[2], x[3], rest)
        r = hinge_jvp(h, ti.math.vec3(0), ti.math.vec3(0), ti.math.vec3(0), ti.Vector([0.0, -x[3].z, x[3].y]))
        return ti.Vector(
            [
                h.sine,
                h.cosine,
                h.raw,
                h.relative,
                ti.cast(h.raw_ok, ti.f32),
                ti.cast(h.relative_ok, ti.f32),
                ti.cast(h.status, ti.f32),
                r.sine,
                r.cosine,
            ]
        )

    for angle in (0.0, 0.37, -0.9, np.pi - 0.002, np.pi + 0.002, np.pi, -np.pi, np.pi + 0.37):
        p = fold(angle)
        x.from_numpy(p)
        v = np.array(probe(0.37))
        expected = oracle(p, 0.37)
        assert v[6] == OK
        np.testing.assert_allclose(v[:2], expected[4:6], atol=4.0e-7)
        np.testing.assert_allclose(v[7:], [np.cos(angle), -np.sin(angle)], atol=5.0e-7)
        for j in range(2):
            ok = abs(expected[6 + j]) < np.pi - 1.0e-4
            assert v[4 + j] == int(ok)
            if ok:
                assert v[2 + j] == pytest.approx(expected[6 + j], abs=2.0e-6)
    p = fold(0.4)
    for ids, sign in (([1, 0, 2, 3], -1), ([0, 1, 3, 2], -1), ([1, 0, 3, 2], 1)):
        x.from_numpy(p[ids])
        assert probe(0.0)[2] == pytest.approx(sign * 0.4, abs=1.0e-6)
    for y, code in ((0.0, COLLAPSED), (1.0e-7, SINGULAR)):
        p[2] = [0.4, y, 0]
        x.from_numpy(p)
        assert probe(0.0)[6] == code


@test_utils.test(arch=ARCHS, fast_math=False)
def test_incidence_and_physical_order():
    p = fold(0.4)
    t = np.array([[0, 1, 2], [1, 0, 3]])
    corners = np.arange(6).reshape(2, 3)
    data = SurfaceData(p, t, np.zeros((6, 2)), corners, corners)
    perm = np.array([2, 3, 1, 0])
    for rows in ([0, 1], [1, 0]):
        mesh = data.mesh(vertex_map=perm, face_order=rows)
        table = HingeTable(mesh.faces)
        np.testing.assert_array_equal(table.vertices, [perm])
        np.testing.assert_array_equal(table.faces, [[0, 1]])
        assert (table.status == BOUNDARY).sum() == 4
    for faces, code in (
        ([[0, 1, 2], [0, 1, 3]], WINDING),
        ([[0, 1, 2], [1, 0, 3], [0, 1, 4]], NONMANIFOLD),
        ([[0, 1, 2], [1, 0, 2]], COLLAPSED),
    ):
        table = HingeTable(ti.Mesh(np.vstack((p, [1, 2, 3])), np.array(faces)).faces)
        assert code in table.status and table.count == 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_differentials():
    p = np.array([[0.1, 0.2, -0.3], [1.5, 0.3, 0.1], [0.1, 1.0, 0.4], [-0.2, -0.6, 0.4]], "f")
    rng = np.random.default_rng(37)
    dx = rng.normal(size=(4, 3)).astype("f")
    w = np.array([0.3, 0.5, -0.7, 0.6, 0.8, 0.2, 0.3, -0.1])
    x, d, out = [ti.Vector.field(3, ti.f32, shape=4) for _ in range(3)]
    d.from_numpy(dx)

    @ti.kernel
    def check() -> ti.types.vector(8, ti.f32):
        a, b, c = x[0], x[1], x[2]
        h = hinge(a, b, c, x[3], 0.2)
        r = hinge_jvp(h, d[0], d[1], d[2], d[3])
        q = face_jvp(a, b, c, d[0], d[1], d[2])
        scatter_hinge(out, ti.Vector([0, 1, 2, 3]), h, 0.8, 0.2, 0.3, -0.1)
        g0, g1, g2 = face_vjp(a, b, c, 0.3, ti.Vector([0.5, -0.7, 0.6]))
        out[0] += g0
        out[1] += g1
        out[2] += g2
        return ti.Vector([q.area, q.normal.x, q.normal.y, q.normal.z, r.sine, r.cosine, r.raw, r.relative])

    for s in (1.0, 0.125, 4.0):
        X = (p * s).astype(float)
        x.from_numpy(X.astype("f"))
        out.fill(0)
        actual = np.array(check())
        ref = (oracle(X + 1.0e-5 * s * dx.astype(float), 0.2) - oracle(X - 1.0e-5 * s * dx.astype(float), 0.2)) / (
            2.0e-5 * s
        )
        np.testing.assert_allclose(actual, ref, rtol=8.0e-6, atol=2.0e-6)
        np.testing.assert_allclose((out.to_numpy().astype(float) * dx).sum(), w @ actual, rtol=4e-6, atol=2e-6)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_face_ad():
    x = ti.Vector.field(3, ti.f32, shape=3, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.array([[0, 1, 0.1], [1, 2, 0], [2, -0.25, 0.3]], "f"))

    @ti.kernel
    def observe():
        m = face(x[0], x[1], x[2])
        loss[None] = 0.4 * m.area + m.normal.dot(ti.Vector([0.1, 0.2, 0.7]))

    @ti.kernel
    def manual() -> ti.f32:
        a, b, c = face_vjp(x[0], x[1], x[2], 0.4, ti.Vector([0.1, 0.2, 0.7]))
        return (a - x.grad[0]).norm() + (b - x.grad[1]).norm() + (c - x.grad[2]).norm()

    with ti.ad.Tape(loss):
        observe()
    assert manual() < 2.0e-6


@test_utils.test(arch=ARCHS, fast_math=False)
def test_angle_covariance_and_balance():
    x = ti.Vector.field(3, ti.f32, shape=4)
    out = ti.Vector.field(3, ti.f32, shape=4)

    @ti.kernel
    def pull() -> ti.f32:
        h = hinge(x[0], x[1], x[2], x[3], 0.2)
        scatter_hinge(out, ti.Vector([0, 1, 2, 3]), h, 0.0, 0.0, 1.0, 0.0)
        return h.raw

    p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 1.0, 0.25], [1.5, -0.25, 0.5]])
    x.from_numpy(p.astype("f"))
    angle = pull()
    g = out.to_numpy().astype(float)
    np.testing.assert_allclose(g.sum(0), 0, atol=2.0e-7)
    np.testing.assert_allclose(np.cross(p - [0.5, -0.25, 1], g).sum(0), 0, atol=4.0e-7)
    R = np.eye(3)[[2, 0, 1]]
    for order, sign in (([0, 1, 2, 3], 1), ([1, 0, 2, 3], -1), ([0, 1, 3, 2], -1), ([1, 0, 3, 2], 1)):
        x.from_numpy((4 * p[order] @ R.T + [0.25, 0.75, -1.0]).astype("f"))
        out.fill(0)
        assert pull() == pytest.approx(sign * angle, abs=6e-7)
        np.testing.assert_allclose(out.to_numpy(), sign * g[order] @ R.T / 4, atol=2.0e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_chain_dihedral_direction_and_derivatives():
    # Independent chain convention: successive crosses of the three edges.
    def chain_angle(points):
        u, v, w = np.diff(points, axis=0)
        n, m = np.cross(u, v), np.cross(v, w)
        return np.arctan2(v @ np.cross(n, m) / np.linalg.norm(v), n @ m)

    x, d, g = [ti.Vector.field(3, ti.f32, shape=4) for _ in range(3)]

    @ti.kernel
    def measure(rest: ti.f32) -> ti.types.vector(10, ti.f32):
        p = ti.geometry.dihedral_angle(x[0], x[1], x[2], x[3], rest)
        h = ti.geometry.hinge(x[1], x[2], x[0], x[3], rest)
        j = ti.geometry.hinge_jvp(p, d[0], d[1], d[2], d[3])
        g[0], g[1], g[2], g[3] = ti.geometry.hinge_vjp(p, 0.0, 0.0, 0.0, 1.0)
        return ti.Vector([
            p.raw, p.relative, p.sine + h.sine, p.cosine + h.cosine,
            j.sine, j.cosine, j.relative, ti.cast(p.raw_ok, ti.f32), ti.cast(p.relative_ok, ti.f32),
            ti.cast(p.status, ti.f32),
        ])

    rng = np.random.default_rng(83)
    dx = rng.normal(size=(4, 3)).astype("f").astype(float)
    d.from_numpy(dx.astype("f"))
    for scale in (0.01, 1.0, 4.0):
        points = (scale * rng.normal(size=(4, 3))).astype("f").astype(float)
        x.from_numpy(points.astype("f"))
        value = np.array(measure(0.125))
        theta = chain_angle(points)
        epsilon = scale * 1.0e-6
        delta = epsilon * np.eye(12).reshape(12, 4, 3)
        ref = np.array([(chain_angle(points + u) - chain_angle(points - u)) / (2 * epsilon) for u in delta])
        rate = ref @ dx.ravel()
        np.testing.assert_allclose(value[:4], [theta, np.angle(np.exp(1j * (theta - 0.125))), 0., 0.], atol=2.e-6)
        np.testing.assert_allclose(value[4:7], rate * np.array([np.cos(theta), -np.sin(theta), 1.]),
                                   rtol=1.e-5, atol=2.e-6 / scale)
        np.testing.assert_array_equal(value[7:], [1, 1, OK])
        np.testing.assert_allclose(g.to_numpy().ravel(), ref, rtol=1.e-5, atol=2.e-6 / scale)

    # A relative angle may stay smooth on the raw cut or vice versa.
    for angle, rest, ok in ((0., 0.25, [0, 1]), (np.pi, np.pi, [1, 0])):
        x.from_numpy(fold(angle)[[2, 0, 1, 3]])
        np.testing.assert_array_equal(np.array(measure(rest))[7:], [*ok, OK])
        if not ok[1]:
            np.testing.assert_array_equal(g.to_numpy(), 0.)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_local_hinge_thresholds_are_live():
    @ti.kernel
    def measure(quality: ti.f32, edge2: ti.f32, normal2: ti.f32) -> ti.types.vector(2, ti.i32):
        a, b = ti.math.vec3(0.), ti.math.vec3(1., 0., 0.)
        c, d = ti.math.vec3(0., 0.5, 0.), ti.math.vec3(0., 0., 0.5)
        h = ti.geometry.hinge(a, b, c, d, 0., quality)
        p = ti.geometry.dihedral_angle(c, a, b, d, 0., edge2, normal2)
        return ti.Vector([h.status, p.status])

    np.testing.assert_array_equal(np.array(measure(.1, .5, .1)), [OK, OK])
    np.testing.assert_array_equal(np.array(measure(.5, 1., .1)), [SINGULAR, SINGULAR])
    np.testing.assert_array_equal(np.array(measure(.1, .5, .25)), [OK, SINGULAR])
