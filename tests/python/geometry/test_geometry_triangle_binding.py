import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import MaterialRows, bind_triangles
from taichi_forge.geometry.experimental import WorldSurface

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def layers():
    return dict(
        rest=np.array(
            [[0.0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 1], [3, 0, 1], [0, 3, 1]]
        ),
        triangles=np.array([[0, 1, 2], [3, 4, 5]]),
        vertex_index=np.array([3, 6, 1, 5, 0, 4]),
        source=np.array([71, 12]),
        points=np.array([[1.0, 1, 0], [1, 1, 1]]),
    )


def test_fixed_layer_and_layout():
    a = layers()
    b = bind_triangles(**a)
    x = a["rest"]
    np.testing.assert_array_equal(b.face, [71, 12])
    np.testing.assert_array_equal(b.indices, a["vertex_index"][a["triangles"]])
    # The planes pass through one another. No spatial relocation.
    u = np.repeat([[0.2, 0, 2], [-0.2, 0, -2]], 3, axis=0)
    np.testing.assert_allclose(b.transport(u, **a), [[1.2, 1, 2], [0.8, 1, -1]])
    np.testing.assert_allclose(b.gather(x + u, **a), b.transport(u, **a))
    rotated = x[:, [1, 2, 0]] + [3, -1, 2]
    np.testing.assert_allclose(
        b.transport(rotated - x, **a),
        a["points"][:, [1, 2, 0]] + [3, -1, 2],
        atol=4e-16,
    )
    for key in a:
        with pytest.raises(ValueError, match="layout"):
            b.gather(u, **{**a, key: a[key][::-1]})
    perm = np.array([2, 4, 5, 3, 1, 0])
    changed = dict(
        a,
        rest=x[perm],
        vertex_index=a["vertex_index"][perm],
        triangles=np.argsort(perm)[a["triangles"][::-1, ::-1]],
        source=a["source"][::-1],
    )
    c = bind_triangles(**changed)
    np.testing.assert_array_equal(c.face, b.face)
    np.testing.assert_allclose(c.gather(u[perm], **changed), b.gather(u, **a))
    x[0] = 1
    assert not b.rest[0].any()
    with pytest.raises(ValueError):
        b.check(**a)


def test_physical_equivalence_and_seam():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]])
    a = dict(
        rest=x,
        triangles=[[0, 1, 2], [3, 5, 4]],
        vertex_index=np.arange(6),
        points=np.array([[0.25, 0.75, 0], [1.0, 0, 0], [0.25, 0.25, 0]]),
        source=[17, 2],
    )
    assert bind_triangles(**a).status.tolist() == ["ambiguous", "ambiguous", "attached"]
    a["vertex_index"] = [0, 1, 2, 3, 1, 2]
    b = bind_triangles(**a)
    np.testing.assert_array_equal(b.face, [2, 2, 17])
    np.testing.assert_allclose(b.gather(x, **a), a["points"])
    np.testing.assert_allclose(
        b.transpose(np.ones((3, 3)), 4, **a)[:, 0], [0.5, 1.5, 1, 0]
    )
    with pytest.raises(ValueError, match="inconsistent"):
        b.gather(np.arange(18.0).reshape(6, 3), **a)
    a["triangles"] = [[0, 1, 2], [3, 2, 1]]
    np.testing.assert_array_equal(bind_triangles(**a).face, b.face)
    assert bind_triangles(**a, budget=1).status[0] == "exhausted"


def test_projection_not_boundary_clamping_or_rotation():
    a = layers()
    a["points"] = np.array([[1.0, 1, 0.125], [1, 1, 0.5], [2.01, 2, 0], [6, 1, 0]])
    assert bind_triangles(**a).status.tolist() == ["outside"] * 4
    b = bind_triangles(**a, project=0.5)
    assert b.status.tolist() == ["projected", "ambiguous", "outside", "outside"]
    assert bind_triangles(**a, tolerance=0.125).status[0] == "attached"
    assert bind_triangles(**a, project=np.nextafter(0.125, 0)).status[0] == "outside"
    np.testing.assert_allclose(b.residual[0], [0, 0, 0.125])
    rotation = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    y = a["rest"] @ rotation.T
    np.testing.assert_allclose(b.gather(y, **a)[0], [1, 0, 1])
    np.testing.assert_allclose(b.transport(y - a["rest"], **a)[0], [1, 0, 1.125])
    assert np.isnan(b.gather(y, **a)[1:]).all()
    with pytest.raises(ValueError):
        b.transpose(np.ones((4, 3)), 7, **a)
    assert bind_triangles(**a, allowed=[12], project=0.5).face[1] == 12


def test_precision_and_degeneracy():
    a = layers()
    x = a["rest"]
    x[3:] = x[:3]
    a["points"] = a["points"][:1]
    assert bind_triangles(**a).status[0] == "ambiguous"
    x[3:, 2] = 2**-18
    assert bind_triangles(**a).face[0] == 71
    assert bind_triangles(**a, tolerance=2**-18).status[0] == "ambiguous"
    for key in ("rest", "points"):
        a[key][:, 2] += 2**20
    assert bind_triangles(**a).face[0] == 71
    for key in ("rest", "points"):
        a[key] = a[key].astype("f")
    assert bind_triangles(**a).status[0] == "ambiguous"
    assert bind_triangles(**a, allowed=[71]).face[0] == 71
    for h in (0.0, 2**-46):
        b = bind_triangles(
            np.array([[0.0, 0, 0], [1, 0, 0], [2, h, 0]]),
            [[0, 1, 2]],
            np.array([[0.5, 0, 0], [3, 0, 0]]),
        )
        assert b.status.tolist() == ["ill", "outside"]


@test_utils.test(arch=ARCHS)
def test_affine_gather_and_physical_transpose():
    a = layers()
    a["points"] = np.array([[1.0, 1, 0], [1.0, 1, 1], [0.5, 1, 0], [1.0, 0.5, 1]])
    b = bind_triangles(**a)
    ids = a["vertex_index"]
    x = np.zeros((7, 3))
    x[ids] = a["rest"]
    v = x @ np.array([[0.3, -0.7, 0.2], [0.1, 0.9, -0.5], [-2, 0, 0.7]]) + [
        0.1,
        0.2,
        0.3,
    ]
    j = np.random.default_rng(551).normal(size=(4, 3)).astype("f")
    W = np.zeros((4, 7))
    W[0, ids[:3]] = [0.5, 0.25, 0.25]
    W[1, ids[3:]] = 1 / 3
    W[2, ids[:3]] = [0.625, 0.125, 0.25]
    W[3, ids[3:]] = [0.5, 1 / 3, 1 / 6]
    np.testing.assert_allclose(
        b.gather(v[ids], **a), W @ v, rtol=0, atol=4 * np.finfo(float).eps
    )
    np.testing.assert_allclose(
        b.transpose(j, 7, **a), W.T @ j, rtol=0, atol=4 * np.finfo(float).eps
    )
    mesh = ti.Mesh(x.astype("f"), ids[a["triangles"]].astype("i"))
    vel, out = [ti.Vector.field(3, ti.f32, shape=7) for _ in range(2)]
    vel.from_numpy(v.astype("f"))
    view = WorldSurface(mesh.faces, 1, mesh.positions, vel, out)
    view.update_all()
    rows = MaterialRows(view, b.indices, b.face, np.full(4, -1), capacity=4)
    rows.refresh(j[None], weights=b.weights[None].astype("f"))
    out.fill(0)
    rows.apply()
    f = out.to_numpy().astype(float)
    np.testing.assert_allclose(rows.position.to_numpy()[0], W @ x, atol=2e-7)
    np.testing.assert_allclose(rows.velocity.to_numpy()[0], W @ v, atol=3e-7)
    np.testing.assert_allclose(f, W.T @ j, atol=2e-7)
    o = [0.2, -0.6, 0.7]
    np.testing.assert_allclose(f.sum(0), j.astype(float).sum(0), atol=3e-7)
    np.testing.assert_allclose(
        np.cross(x - o, f).sum(0), np.cross(W @ x - o, j).sum(0), atol=6e-7
    )
    np.testing.assert_allclose((v * f).sum(), ((W @ v) * j).sum(), atol=6e-7)


def test_hole_and_disconnected_patches():
    # An annulus, with a hole strictly within the global bounding box.
    xy = np.array(
        [[-2, -2], [2, -2], [2, 2], [-2, 2], [-1, -1], [1, -1], [1, 1], [-1, 1]]
    )
    x = np.column_stack((xy, np.zeros(8)))
    i = np.arange(4)
    j = (i + 1) % 4
    t = np.stack((i, j, i + 4, j, j + 4, i + 4), axis=1).reshape(-1, 3)
    points = np.array([[0.99, 0, 0], [1, 0, 0], [1.01, 0, 0.01]])
    b = bind_triangles(x, t, points, project=0.05)
    assert b.status.tolist() == ["outside", "attached", "projected"]


@test_utils.test(arch=ARCHS)
def test_spatial_winner_does_not_identify_material():
    a = layers()
    a["rest"][3:] = a["rest"][:3]
    mesh = ti.Mesh(a["rest"].astype("f"), a["triangles"].astype("i"))
    tree = mesh.faces.build_bvh(mesh.positions)

    @ti.kernel
    def winner() -> ti.i32:
        h = tree.closest_point(ti.math.vec3(1, 1, 0), mesh.positions)
        return h.face

    assert winner() == 0
    assert bind_triangles(**a).status[0] == "ambiguous"
    assert bind_triangles(**a, allowed=[12]).face[0] == 12
