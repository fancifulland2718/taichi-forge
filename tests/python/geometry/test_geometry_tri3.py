import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import SurfaceData, Tri3

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def vec(p):
    f = ti.Vector.field(3, ti.f32, shape=len(p))
    f.from_numpy(np.array(p, "f"))
    return f


def field(a, dtype=ti.f32):
    f = ti.field(dtype, shape=len(a))
    f.from_numpy(np.array(a, "f" if dtype == ti.f32 else "i"))
    return f


def oracle(x, e):
    a, b, c = x.astype(float)[e].transpose(1, 0, 2)
    d = np.stack([b - a, c - a], axis=2)
    inv = np.linalg.pinv(d)
    G = np.concatenate((-inv.sum(1, keepdims=True), inv), axis=1)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    return G, area * 0.5, n / area[:, None]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_local_principal_stretches():
    @ti.kernel
    def run(F: ti.types.matrix(3, 2, ti.f32)) -> ti.types.vector(10, ti.f32):
        s = ti.geometry.principal_stretches(F)
        return ti.Vector([
            s.minimum, s.maximum, s.half_gap, s.gram[0, 0], s.gram[0, 1], s.gram[1, 1],
            s.normal[0], s.normal[1], s.normal[2], ti.cast(s.valid, ti.f32),
        ])

    rotation = np.array([[.6, -.64], [.8, .48], [0., .6]])
    basis = np.array([[.6, -.8], [.8, .6]])
    for small, large in (
        (1.e-4, 1.), (2.e-4, 1.), (1.e-4, 2.e-4), (1.e-4, 1.e-4),
        (1., 1.), (2.**-40, 2.**-39), (2.**39, 2.**40),
    ):
        D = np.diag([large, small])
        for F in (np.eye(3, 2) @ D, rotation @ D @ basis):
            x = F.astype("f").astype(float)
            y = np.asarray(run(x.astype("f")))
            assert y[-1] == 1
            singular = np.linalg.svd(x, compute_uv=False)
            gram = x.T @ x
            normal = np.cross(x[:, 0], x[:, 1])
            np.testing.assert_allclose(y[:2], singular[::-1], rtol=3.e-6, atol=0.)
            np.testing.assert_allclose(y[2], np.ptp(singular**2) / 2, atol=3.e-7 * np.trace(gram))
            if y[2] == 0:
                assert y[0] == y[1]
            np.testing.assert_allclose(y[3:6], gram[[0, 0, 1], [0, 1, 1]], atol=3.e-7 * np.trace(gram))
            np.testing.assert_allclose(y[6:9], normal / np.linalg.norm(normal), atol=3.e-6)
    # Det(F.xy) = -h^2. The first-order terms must cancel before
    # the low product enters the sum, including in Vulkan shaders.
    for k in range(6, 24):
        h = 2.0**-k
        F = np.array([[1, 1 + h], [1 + h, 1 + 2 * h], [0, 0]], "f")
        y = np.asarray(run(F))
        assert y[9] == 1 and y[8] == -1
        np.testing.assert_allclose(y[0] * y[1], h * h, rtol=2e-6, atol=0)
    for x in (np.zeros((3, 2)), np.array([[1., 2.], [3., 6.], [5., 10.]]), np.eye(3, 2) * 1.e30):
        assert not run(x.astype("f"))[9]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_tangent_pairing_and_mapping():
    p = np.array([[0, 0, 0], [2, 0, 0], [0.25, 0.75, 0.5], [0.5, -1, 1]], "f")
    e = np.array([[0, 1, 2], [1, 0, 3]])
    order = np.array([2, 0, 3, 1])
    rest = np.empty_like(p)
    rest[order] = p
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    x = (2 * rest @ R.T + [0.5, 1, -0.5]).astype("f")
    mesh = ti.Mesh(rest, e, vertex_map=order)
    view = Tri3(mesh.faces, mesh.positions, vec(x))
    ids = order[e]
    G, A, n = oracle(x, ids)
    H, B, _ = oracle(rest, ids)
    np.testing.assert_allclose(view.current.area.to_numpy(), 4 * B, rtol=1.0e-6)
    np.testing.assert_allclose(view.stretch.to_numpy(), 2.0, atol=1.0e-6)
    basis = np.cross(rest[ids[:, 1]] - rest[ids[:, 0]], rest[ids[:, 2]] - rest[ids[:, 0]])
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    t = rest[ids[:, 1]] - rest[ids[:, 0]]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    np.testing.assert_allclose(view.F.to_numpy(), 2 * R @ np.stack([t, np.cross(basis, t)], axis=2), atol=1.0e-6)
    a = np.array([0.25, -2, 0.5])
    u = field(x @ a + 3)
    v = vec(x)
    q = vec([[1, 2, -3], [3, -0.5, 1]])
    g = vec(np.zeros((2, 3)))
    J = ti.Matrix.field(3, 3, ti.f32, shape=2)
    z = field(np.zeros(4))
    f = vec(np.zeros((4, 3)))

    @ti.kernel
    def run(ref: ti.template()):
        for i in range(2):
            g[i] = view.gradient(i, u, ref)
            J[i] = view.jacobian(i, v, ref)
            view.add_transpose(i, q[i], z, ref)
            view.add_transpose(i, q[i].outer_product(q[i]), f, ref)

    Q = q.to_numpy().astype(float)
    T = Q[:, :, None] * Q[:, None, :]
    for ref, L, W in ((False, G, A), (True, H, B)):
        z.fill(0)
        f.fill(0)
        run(ref)
        exact = np.einsum("fij,fi->fj", L, u.to_numpy()[ids])
        np.testing.assert_allclose(g.to_numpy(), exact, atol=2e-6)
        np.testing.assert_allclose(J.to_numpy(), x[ids].transpose(0, 2, 1) @ L, atol=1e-6)
        if not ref:
            np.testing.assert_allclose(g.to_numpy(), a - (n @ a)[:, None] * n, atol=2e-6)
        np.testing.assert_allclose(u.to_numpy() @ z.to_numpy(), np.sum(W[:, None] * Q * exact), atol=5e-6)
        np.testing.assert_allclose(
            (x * f.to_numpy()).sum(), np.sum(W[:, None, None] * T * (x[ids].transpose(0, 2, 1) @ L)), atol=1.0e-5
        )
    u.fill(7.0)
    run(False)
    np.testing.assert_array_equal(g.to_numpy(), 0)
    v.from_numpy((rest @ R.T + [0.5, 1, -0.5]).astype("f"))
    view.update(v)
    np.testing.assert_allclose(view.stretch.to_numpy(), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(view.current.area.to_numpy(), B, atol=1.0e-6)
    np.testing.assert_allclose(view.F.to_numpy(), R @ np.stack([t, np.cross(basis, t)], axis=2), atol=1.0e-6)
    view.rebase(v, v)
    np.testing.assert_allclose(view.stretch.to_numpy(), 1.0, atol=1.0e-6)
    v[order[2]] = v[order[0]]
    view.update(v)
    np.testing.assert_array_equal(view.F.to_numpy()[0], 0)
    assert view.current.area[1] > 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection_and_refinement():
    # Split only the large face through its centroid. At either common
    # endpoint two of the three new large faces remain incident.
    p = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, -9, 0]], "f")
    for split in (False, True):
        e = [[0, 1, 2], [1, 0, 3]]
        x = p.copy()
        if split:
            x = np.vstack((x, x[[1, 0, 3]].mean(0)))
            e = e[:1] + [[1, 0, 4], [0, 3, 4], [3, 1, 4]]
        m = ti.Mesh(x, np.array(e))
        y = x.copy()
        y[y[:, 1] < 0, 1] *= 2
        a = Tri3(m.faces, m.positions, vec(y))
        value = field([0] + [1] * (len(e) - 1))
        mask = field(np.ones(len(e)), ti.i32)
        for mode, weight, integral in (
            ("equal", 2 / 3 if split else 0.5, None),
            ("reference", 6 / 7 if split else 0.9, 9.0),
            ("current", 12 / 13 if split else 18 / 19, 18.0),
        ):
            a.project(value, mask, mode)
            np.testing.assert_allclose(a.value.to_numpy()[:2], weight, atol=2e-7)
            if integral:
                assert a.mass.to_numpy() @ a.value.to_numpy() == pytest.approx(integral, abs=2.0e-6)
            else:
                areas = a.reference.area.to_numpy().astype(float)
                nodal = a.value.to_numpy().astype(float)
                np.testing.assert_allclose(areas @ nodal[e].mean(1), 73 / 9 if split else 19 / 3, atol=5e-7)
        mask[0] = 0
        a.project(value, mask)
        np.testing.assert_allclose(a.value.to_numpy()[:3], [1, 1, 0])
        assert a.mass[2] == 0
        np.testing.assert_allclose(a.out.to_numpy()[:, 2], 1.0, rtol=np.finfo("f").eps)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_cotangent_and_skinny():
    p = np.array([[0, 0, 0], [1, 0, 0], [0.3, 0.2, 0], [1, 2.0**-14, 0], [2, 0, 0]], "f")
    e = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    mesh = ti.Mesh(p, e)
    view = Tri3(mesh.faces, mesh.positions, mesh.positions)
    u = field(np.zeros(len(p)))
    out = field(np.zeros(len(p)))

    @ti.kernel
    def apply():
        for i in range(3):
            view.add_transpose(i, view.gradient(i, u), out)

    K = np.zeros((len(p), len(p)))
    for row in e[:2]:
        for i, j, k in (np.roll(row, t) for t in range(3)):
            a, b = p[[i, j]].astype(float) - p[k]
            w = 0.5 * a.dot(b) / np.linalg.norm(np.cross(a, b))
            K[i, i] += w
            K[j, j] += w
            K[i, j] -= w
            K[j, i] -= w
    assert K[0, 1] > 0
    assert view.reference.area[2] == 0
    assert view.reference.area[1] == 2.0**-15
    for j in range(len(p)):
        u.from_numpy(np.eye(len(p), dtype="f")[j])
        out.fill(0)
        apply()
        np.testing.assert_allclose(out.to_numpy(), K[:, j], rtol=2.0e-6, atol=3.0e-7)
    # Integral of a constant ambient flux against a linear scalar gradient
    # equals the outward conormal flux on the boundary of each planar patch.
    u.from_numpy(p[:, 1].copy())

    @ti.kernel
    def boundary():
        for i in range(2):
            view.add_transpose(i, ti.Vector([0.0, 1.0, 0.0]), out)

    out.fill(0)
    boundary()
    assert u.to_numpy() @ out.to_numpy() == pytest.approx(0.1 + 2.0**-15, abs=1.0e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_split_corners_are_not_physical_nodes():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "f")
    e = np.array([[0, 1, 2], [1, 0, 3]])
    slots = np.arange(6).reshape(2, 3)
    data = SurfaceData(p, e, np.arange(12, dtype="f").reshape(6, 2), slots, slots)
    order = np.array([1, 0])
    perm = np.array([2, 0, 3, 1])
    mesh = data.mesh(vertex_map=perm, face_order=order)
    corners = data.corners(mesh, expanded=True)
    corners.refresh(mesh.positions)
    a = Tri3(mesh.faces, mesh.positions, mesh.positions)
    a.project(field(np.array([2.0, 8.0])[order]), field([1, 1], ti.i32))
    assert a.n == 4 and corners.positions.shape == (6,)
    np.testing.assert_allclose(a.value.to_numpy()[perm], [5, 5, 2, 8])
    rows = corners.rows.to_numpy()
    where = rows[:, 0] == 0
    assert len(np.unique(rows[where, 1])) == 2
    assert abs(np.prod(corners.normals.to_numpy()[where], axis=0).sum()) < 1.0e-6
    np.testing.assert_allclose(a.out.to_numpy()[perm[0]], [0.0, 2.0**-0.5, 2.0**-0.5], atol=2.0e-7)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_projection_lifetime():
    mesh = ti.Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f"), np.array([[0, 1, 2]]))
    x = mesh.positions
    view = Tri3(mesh.faces, x, x)
    values, mask = field([2]), field([1], ti.i32)
    for step in range(3):
        assert not view.projection_current
        with pytest.raises(RuntimeError, match="project"):
            _ = view.projection
        values[0] = 2 + step
        view.project(values, mask)
        assert view.projection_current
        value, mass, normal = view.projection
        assert value is view.value and mass is view.mass and normal is view.out
        np.testing.assert_array_equal(value.to_numpy(), np.full(3, 2 + step))
        if step == 0:
            x[2] = [0.0, 2.0, 0.0]
            view.update(x)
        elif step == 1:
            view.rebase(x, x)
