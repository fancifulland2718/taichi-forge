from collections import defaultdict
import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils

D = ti.geometry.SurfaceData


def check_shell(data, chi):
    p, t = data.positions.astype(float), data.triangles
    assert len(np.unique(np.sort(t, axis=1), axis=0)) == len(t)
    a, b, c = p[t].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    assert np.all(np.linalg.norm(cross, axis=1) > 0)
    assert np.sum((a - p.mean(0)) * cross) > 0
    directed, links = {}, defaultdict(dict)
    for f, tri in enumerate(t):
        for k in range(3):
            i, j, h = np.roll(tri, -k)
            assert (i, j) not in directed
            directed[i, j] = f
            links[h][i] = j
    inc = data.incidence
    assert len(directed) == 2 * len(inc.edges)
    assert not (inc.winding.size or inc.boundary.size or inc.nonmanifold.size)
    assert len(links) == len(p)
    assert len(p) - len(directed) // 2 + len(t) == chi
    for link in links.values():
        start = j = next(iter(link))
        while j in link:
            j = link.pop(j)
        assert j == start and not link
    visited, stack = set(), [0]
    while stack:
        f = stack.pop()
        if f in visited:
            continue
        visited.add(f)
        for k in range(3):
            _, i, j = np.roll(t[f], -k)
            assert inc.adjacent[f, k] == directed[j, i]
            assert set(inc.edges[inc.opposite[f, k]]) == {i, j}
            stack.append(directed[j, i])
    assert len(visited) == len(t)
    assert all(len(fan) == 1 for fan in data.fans)
    r = data.render
    np.testing.assert_array_equal(r.rows[r.indices], np.stack([t, data.uv_indices, data.normal_indices], axis=2))
    offsets, rows = r.vertex_rows
    for i in range(len(p)):
        assert np.all(r.rows[rows[offsets[i] : offsets[i + 1]], 0] == i)


@pytest.mark.parametrize("n,m", [(3, 2), (7, 5), (10, 6)])
def test_closed(n, m):
    for data in (D.sphere(1, n, m), D.ellipsoid([1, 2, 3], n, m), D.box([1, 2, 3]), D.cylinder(1, 0.5, n)):
        check_shell(data, 2)
    for h in (0, 1e-8, 1):
        d = D.capsule(1, h, n, m // 2)
        assert len(d.positions) == 2 + n * (2 * (m // 2) - int(h == 0))
        check_shell(d, 2)
    check_shell(D.torus(2, 1, n, max(3, m)), 0)
    d = D.washer(1, 1 + 2**-20, 0.01, n)
    check_shell(d, 0)
    inner = np.arange(4 * n, 6 * n)
    assert np.all(np.sum(d.normals().face[inner, :2] * d.positions[d.triangles[inner, 0], :2], axis=1) < 0)


def test_validation():
    for func, args in [
        (D.washer, (1, 1 + 2**-27, 0.2)),
        (D.sphere, (1, 2)),
        (D.sphere, (0,)),
        (D.capsule, (1, -1)),
        (D.torus, (1, 1)),
        (D.box, ([1, np.inf, 1],)),
        (D.cylinder, (1, 1e-55)),
    ]:
        with pytest.raises(ValueError):
            func(*args)


def soup(p, t):
    t = np.asarray(t)
    return D(p, t, [[0, 0]], np.zeros_like(t), t)


def test_localize():
    d = D.box([1] * 3)
    p, t = d.positions, d.triangles.copy()
    assert len(soup(p, t[1:]).incidence.boundary) == 3
    t[0] = t[0, ::-1]
    assert len(soup(p, t).incidence.winding) == 3
    assert len(soup(p, np.vstack([t, t[0]])).incidence.nonmanifold) == 3
    t = d.triangles
    shells = soup(np.vstack((p, p)), np.vstack((t, t + 8)))
    assert len(shells.incidence.edges) == 36
    shared = soup(np.vstack((p, p[1:])), np.vstack((t, np.where(t == 0, 0, t + 7))))
    assert not shared.incidence.boundary.size
    assert [len(fan) for fan in shared.fans] == [2] + [1] * 14
    zero = soup(p[:3], [[0, 1, 2], [0, 2, 1]]).normals()
    assert not zero.vertex.any() and not zero.edge.any()
    assert not d.normals(np.zeros_like(p)).face.any()


def test_independent_slots():
    d = D.cylinder(1, 1, 8)
    n = d.normals()
    # Two UV slots at the meridian for the same side normal; cap shares
    # the rim UV with the side but has its own normal.
    entries = d.render.rows[d.render.rows[:, 0] == 1]
    assert len(np.unique(entries[:, 2])) == 2
    assert len(entries) == 4
    assert len(np.unique(entries[:, 1])) == 2
    assert np.all(np.ptp(d.uv[d.uv_indices][:, :, 0], axis=1) <= 0.125)
    np.testing.assert_allclose(
        n.shading[entries[:, 2]] @ n.shading[entries[:, 2]].T,
        [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
        atol=1e-6,
    )
    assert not np.allclose(n.shading[entries[0, 2]], n.vertex[1])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_borrow_order():
    d = D.cylinder(1, 1, 8)
    perm = np.roll(np.arange(len(d.positions)), 3)
    order = np.arange(len(d.triangles))[::-1]
    m = d.mesh(vertex_map=perm, face_order=order)
    x = ti.Vector.ndarray(3, ti.f32, len(perm))
    x.from_numpy(m.positions.to_numpy() + 1)
    b = m.with_positions(x)
    assert b.faces is m.faces and b.positions is x
    np.testing.assert_array_equal(b.faces.source_face.to_numpy(), order)
    np.testing.assert_array_equal(m.positions.to_numpy()[perm], d.positions)
    np.testing.assert_array_equal(b.faces.vertices.to_numpy(), d.triangles[order])
    assert d.mesh(x).positions is x
