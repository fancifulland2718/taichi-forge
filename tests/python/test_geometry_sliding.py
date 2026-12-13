import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._features import triangle_sphere
from taichi_forge.geometry._sliding import (
    CLIPPED,
    GRAZING,
    OK,
    STALE,
    THIN,
    TRANSITION,
    UNCERTAIN,
    ZERO_DISTANCE,
    attribute_jvp,
    attribute_vjp,
    contact_frame,
    contact_jvp,
    contact_vjp,
    ray_frame,
    ray_jvp,
    ray_vjp,
    scatter_positions,
)

from tests import test_utils
from tests.python.test_geometry import ARCHS

TRI = np.eye(3, dtype="f")[[2, 0, 1]]
TRI[0] = 0


def observe(x, p, d, r, ray):
    a, b, c = x
    e, f = b - a, c - a
    u, v, t = np.linalg.solve(
        np.column_stack([e, f, -d if ray else np.cross(e, f)]), p - a
    )
    w = np.array([1 - u - v, u, v])
    if ray:
        assert min(w) > 0 and 0 < t < 2
        return np.r_[w, w @ x, t]
    options = [] if min(w) < 0 else [w]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        z = x[j] - x[i]
        l = np.clip((p - x[i]) @ z / (z @ z), 0, 1)
        options.append((1 - l) * np.eye(3)[i] + l * np.eye(3)[j])
    w = min(options, key=lambda wt: np.linalg.norm(wt @ x - p))
    q = w @ x
    distance = np.linalg.norm(q - p)
    return np.r_[w, q, (q - p) / distance, distance - r]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_active_differentials():
    x, dx = [ti.Vector.field(3, ti.f32, 3) for _ in range(2)]

    @ti.kernel
    def evaluate(
        p: ti.math.vec3,
        d: ti.math.vec3,
        dp: ti.math.vec3,
        dd: ti.math.vec3,
        ray: ti.i32,
    ) -> ti.types.vector(13, ti.f32):
        a, b, c = x[0], x[1], x[2]
        v = ti.Matrix.rows([dx[0], dx[1], dx[2]])
        stamp = ti.math.ivec4(2)
        l = ti.Vector([0.3, -0.1, 0.6])
        m = ti.Vector([-0.8, 0.3, 0.2])
        n = ti.Vector([0.5, -0.1, 0.9])
        z = ti.math.vec3(0.0)
        w, q, r = z, z, z
        s, dot = 0.0, 0.0
        feature, status = 3, 0
        if ray:
            # Independent value solve, only the selected branch enters the operator.
            u = ti.Matrix.cols([b - a, c - a, -d]).inverse() @ (p - a)
            h = ray_frame(
                a,
                b,
                c,
                ti.Vector([1.0 - u.x - u.y, u.x, u.y]),
                u.z,
                d,
                0.0,
                2.0,
                stamp,
                True,
            )
            j = ray_jvp(h, stamp, v, dp, dd)
            g = ray_vjp(h, stamp, l, m, 0.7)
            w, q, s, status = j.weights, j.point, j.t, j.status
            dot = (v * g.x).sum() + dp.dot(g.origin) + dd.dot(g.direction)
        else:
            hit = triangle_sphere(a - p, b - p, c - p, 0.1)
            h2 = contact_frame(a, b, c, hit.weights, hit.first, stamp, hit.valid)
            j2 = contact_jvp(h2, stamp, v, dp, 0.15)
            g2 = contact_vjp(h2, stamp, l, m, n, 0.7)
            feature, status = h2.feature, j2.status
            w, q, r, s = j2.weights, j2.point, j2.normal, j2.gap
            dot = (v * g2.x).sum() + dp.dot(g2.center) + 0.15 * g2.radius
        return ti.Vector(
            [
                w.x,
                w.y,
                w.z,
                q.x,
                q.y,
                q.z,
                r.x,
                r.y,
                r.z,
                s,
                dot,
                ti.cast(feature, ti.f32),
                ti.cast(status, ti.f32),
            ]
        )

    rng = np.random.default_rng(38)
    tri = TRI.astype(float)
    d = np.array([0.13, -0.09, -2.0])
    for feature, p in enumerate(
        [[-0.3, -0.2, 0.7], [0.3, -0.4, 0.6], [0.25, 0.25, 0.9], [0.25, 0.25, 0.9]], 1
    ):
        p = np.array(p)
        ray = feature == 4
        for _ in range(4):
            y = tri + 0.02 * rng.normal(size=(3, 3))
            v, dp, dd = rng.normal(size=(3, 3)), rng.normal(size=3), rng.normal(size=3)
            x.from_numpy(y.astype("f"))
            dx.from_numpy(v.astype("f"))
            res = np.array(evaluate(p, d, dp, dd, ray))
            assert res[11] == min(feature, 3) and res[12] == OK
            lhs = res[:10] @ np.array(
                [0.3, -0.1, 0.6, -0.8, 0.3, 0.2, 0.5, -0.1, 0.9, 0.7]
            )
            np.testing.assert_allclose(lhs, res[10], atol=3e-6)

            def value(h):
                return observe(y + h * v, p + h * dp, d + h * dd, 0.1 + h * 0.15, ray)

            for step in (1e-4, 1e-5, 1e-6):
                fd = (value(step) - value(-step)) / (2 * step)
                np.testing.assert_allclose(
                    res[[0, 1, 2, 3, 4, 5, 9]] if ray else res[:10],
                    fd,
                    atol=5e-6,
                    rtol=2e-6,
                )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_uv_and_physical_pullback():
    perm = np.array([2, 0, 1])
    stored = np.empty_like(TRI)
    stored[perm] = TRI
    mesh = ti.Mesh(stored, np.array([[0, 1, 2]]), vertex_map=perm)
    s, x = mesh.faces, mesh.positions
    uv, duv, grad = [ti.Vector.field(2, ti.f32, 4) for _ in range(3)]
    uv.from_numpy(np.array([[0, 0], [0, 1], [3, 3], [1, 0]], "f"))
    out = ti.Vector.field(3, ti.f32, 3)

    @ti.kernel
    def slide() -> ti.types.vector(8, ti.f32):
        o = ti.Vector([0.25, 0.25, 1.0])
        d = ti.Vector([0.0, 0.0, -2.0])
        z = ti.math.vec3(0.0)
        stamp = ti.math.ivec4(0)
        hit = s.ray_cast(o, d, x, 0.0, 1.0)
        ids = s.indices(hit.index)
        a, b, c = x[ids[0]], x[ids[1]], x[ids[2]]
        h = ray_frame(a, b, c, hit.weights, hit.t, d, 0.0, 1.0, stamp, hit.index >= 0)
        dx = ti.Matrix.rows([b, b, b])
        row = ti.Vector([0, 3, 1])
        j = ray_jvp(h, stamp, dx, z, z)
        u = attribute_jvp(row, h.w, j.weights, uv, duv)
        seed = attribute_vjp(row, h.w, ti.Vector([1.0, 0.0]), uv, grad)
        g = ray_vjp(h, stamp, seed, z, 0.0)
        scatter_positions(ids, g.x, out)
        k = s.closest_point(o, x)
        m = contact_frame(a, b, c, k.weights, k.point - o, stamp, k.index >= 0)
        l = contact_jvp(m, stamp, dx, z, 0.0)
        return ti.Vector(
            [
                u.x,
                u.y,
                j.point.norm(),
                j.t,
                l.gap,
                l.point.norm(),
                l.weights.y,
                ti.cast(j.status + l.status, ti.f32),
            ]
        )

    np.testing.assert_allclose(slide(), [-1, 0, 0, 0, 0, 0, -1, 0])
    np.testing.assert_allclose(grad.to_numpy()[:, 0], [0.5, 0.25, 0, 0.25])
    np.testing.assert_allclose(out.to_numpy()[perm, 0], [-0.5, -0.25, -0.25])
    duv[3] = [2.0, 1.0]
    np.testing.assert_allclose(np.array(slide())[:2], [-0.5, 0.25])
    # AD on the continuous barycentric UV expression at this pose.
    shift = ti.field(ti.f32, shape=(), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def observation():
        a = x[2] + ti.Vector([shift[None], 0.0, 0.0])
        e, f = x[0] - x[2], x[1] - x[2]
        d = ti.Vector([0.0, 0.0, -2.0])
        u = (ti.Vector([0.25, 0.25, 1.0]) - a).dot(d.cross(f)) / e.dot(d.cross(f))
        loss[None] = u * uv[3].x

    with ti.ad.Tape(loss):
        observation()
    np.testing.assert_allclose([loss[None], shift.grad[None]], [0.25, -1.0])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_branch_guards():
    @ti.kernel
    def guards(changed: ti.math.ivec4) -> ti.types.vector(10, ti.i32):
        a, b, c = (
            ti.math.vec3(0.0),
            ti.Vector([1.0, 0.0, 0.0]),
            ti.Vector([0.0, 1.0, 0.0]),
        )
        w = ti.Vector([0.5, 0.25, 0.25])
        stamp = ti.math.ivec4(0)
        d = b.cross(c)
        edge = ti.Vector([0.5, 0.5, 0.0])
        h = ray_frame(a, b, c, w, 1.0, d, 0.0, 2.0, stamp, True)
        k = contact_frame(a, b, c, w, d, stamp, True)
        return ti.Vector(
            [
                contact_frame(a, b, c, edge, d, stamp, True).status,
                contact_frame(a, b, c, w, a, stamp, True).status,
                contact_frame(a, b, c * 1.0e-6, w, d, stamp, True).status,
                ray_frame(
                    a, b, c, w, 1.0, b + 1.0e-6 * d, 0.0, 2.0, stamp, True
                ).status,
                ray_frame(a, b, c, w, 1.0, d, 0.0, 1.0, stamp, True).status,
                ray_frame(a, b, c, w, 1.0, d, 1.0, 2.0, stamp, True).status,
                ray_frame(a, b, c, edge, 1.0, d, 0.0, 2.0, stamp, True).status,
                contact_frame(a, b, c, w, d, stamp, False).status,
                ray_vjp(h, changed, a, b, 1.0).status,
                contact_vjp(k, changed, b, c, a, 1.0).status,
            ]
        )

    for version in np.eye(4, dtype="i"):
        np.testing.assert_array_equal(
            guards(version),
            [
                TRANSITION,
                ZERO_DISTANCE,
                THIN,
                GRAZING,
                CLIPPED,
                CLIPPED,
                TRANSITION,
                UNCERTAIN,
                STALE,
                STALE,
            ],
        )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_reselection_and_seam():
    # Same physical edge. A continuous attribute can still have different slopes.
    mesh = ti.Mesh(
        np.vstack((TRI, [0.0, -1.0, 0.0])).astype("f"), np.array([[0, 1, 2], [1, 0, 3]])
    )
    other = ti.Mesh(
        np.vstack((TRI, TRI + [0, 0, 2])).astype("f"), np.arange(6).reshape(2, 3)
    )
    s, x = mesh.faces, mesh.positions
    u, y = other.faces, other.positions

    @ti.kernel
    def sample(h: ti.f32) -> ti.types.vector(6, ti.f32):
        p = ti.Vector([0.25, h, 1.0])
        d = ti.Vector([0.0, 0.0, -1.0])
        hit = s.ray_cast(p, d, x, 0.0, 2.0)
        k = s.closest_point(p, x)
        z = u.closest_point(ti.Vector([0.25, 0.25, 1.0 + h]), y)
        ids = s.indices(hit.index)
        f = ray_frame(
            x[ids.x],
            x[ids.y],
            x[ids.z],
            hit.weights,
            hit.t,
            d,
            0.0,
            2.0,
            ti.math.ivec4(0),
            True,
        )
        side = ti.cast(hit.face, ti.f32)
        value = hit.weights.z * (1.0 + side)
        return ti.Vector(
            [
                side,
                ti.cast(k.face, ti.f32),
                ti.cast(z.face, ti.f32),
                value,
                value + side,
                ti.cast(f.status, ti.f32),
            ]
        )

    h = 2.0**-14
    left, mid, right = [np.asarray(sample(t)) for t in (-h, 0.0, h)]
    np.testing.assert_array_equal(mid, [0, 0, 0, 0, 0, TRANSITION])
    # Use a larger step for the squared-distance competition, lost at 1 + h*h in f32.
    assert sample(-0.001)[1] == 1 and sample(0.001)[1] == 0
    assert left[0] == 1 and right[0] == 0 and left[2] == 0 and right[2] == 1
    np.testing.assert_allclose(
        [(mid[3] - left[3]) / h, (right[3] - mid[3]) / h], [-2.0, 1.0]
    )
    assert left[4] - right[4] > 0.99
