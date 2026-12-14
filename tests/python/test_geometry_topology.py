from collections import defaultdict

import numpy as np
import pytest
import taichi_forge as ti


Topology = ti.geometry.SurfaceTopology
D = ti.geometry.SurfaceData


def pair(shared=False, gap=0.0, shift=0.0):
    p = np.vstack([np.zeros(3), np.eye(3)])
    t = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], np.int32)
    offset = np.array([0, 4, 5, 6]) if shared else np.arange(4, 8)
    return np.vstack((p, -p[int(shared) :] - gap)) + shift, np.vstack((t, offset[t[:, ::-1]])).astype(np.int32)


def link_reference(t, count):
    """An explicit link multigraph, independent of corner walks and incidence arrays."""
    result = []
    for v in range(count):
        graph = defaultdict(list)
        for tri in t:
            if v in tri:
                a, b = tri[tri != v]
                graph[a].append(b)
                graph[b].append(a)
        deg = list(map(len, graph.values()))
        parts = 0
        while graph:
            parts += 1
            todo = {next(iter(graph))}
            while todo:
                todo.update(graph.pop(todo.pop(), []))
        kind = (
            "isolated"
            if not parts
            else "branched" if max(deg) > 2 else "multiple" if parts > 1 else "chain" if 1 in deg else "cycle"
        )
        result.append((kind, parts))
    return result


def check(topo):
    d = topo.diagnostics
    assert list(zip(d.links, d.link_components)) == link_reference(topo.triangles, topo.vertex_count)
    assert d.self_intersection == "unchecked"
    return d


def test_two_tetrahedra():
    for shared in (True, False):
        p, t = pair(shared)
        topo = Topology(len(p), t)
        d = check(topo)
        assert len(topo.incidence.edges) == 12
        assert not len(topo.incidence.boundary) and not len(topo.incidence.winding)
        assert len(d.components) == 2
        assert len(set(d.point_components)) == 2 - int(shared)
        assert len(topo.fans[0]) == 1 + int(shared)
        assert all(c.closed_edges and c.winding_consistent and c.orientable and c.euler == 2 for c in d.components)
        assert topo.measure(p).signed_volumes == ((None, None) if shared else (1 / 6, 1 / 6))
    # The two shells can intersect or nest without any change to the link test.
    # Reflecting the positions alone keeps the static facts but reverses signed volume.
    p[4:] = p[:4] + 0.1
    assert topo.measure(p).signed_volumes[1] < 0
    p[4:] = p[[0, 2, 1, 3]] + 0.1
    assert check(topo) is d and min(topo.measure(p).signed_volumes) > 0
    p[4:] = p[[0, 2, 1, 3]] * 0.25 + 0.1
    assert min(topo.measure(p).signed_volumes) > 0 and d.self_intersection == "unchecked"


def test_components_and_boundaries():
    for data in (
        D.sphere(1, 7, 5),
        D.ellipsoid([1, 2, 3], 8, 6),
        D.capsule(1, 0, 7, 3),
        D.box([1] * 3),
        D.cylinder(1, 1, 8),
        D.torus(1, 0.5, 9, 5),
        D.washer(1, 2, 0.1, 7),
    ):
        topo = data.topology
        assert topo.incidence is data.incidence and topo.fans is data.fans
        d = check(topo)
        assert len(d.components) == 1 and d.components[0].volume_applicable
        assert topo.measure(data.positions).signed_volumes[0] > 0
        cut = Topology(len(data.positions), data.triangles[1:])
        assert set(check(cut).boundary_loops[0]) == set(data.triangles[0])
        assert cut.measure(data.positions).signed_volumes == (None,)
    t = np.array([[0, 1, 2], [1, 3, 2], [0, 4, 5]])
    d = check(Topology(7, t))
    assert not d.boundary_loops and d.boundary_failures.tolist() == [0]
    assert d.isolated.tolist() == [6] and d.links[0] == "multiple"
    assert len(d.components) == 2 and len(set(d.point_components)) == 1
    cloth = check(Topology(4, t[:2]))
    loop = cloth.boundary_loops[0]
    assert {tuple(sorted(e)) for e in zip(loop, np.roll(loop, 1))} == {(0, 1), (1, 3), (2, 3), (0, 2)}


def test_bad_rows_and_winding():
    with pytest.raises(ValueError, match="face 1, corner 2, vertex -1"):
        Topology(3, [[0, 1, 2], [0, 1, -1]])
    with pytest.raises(ValueError, match="face 0, corner 1, vertex 4294967297"):
        Topology(3, np.array([[0, 2**32 + 1, 2]], np.uint64))
    bad = Topology(4, [[0, 1, 2], [1, 2, 0], [1, 0, 2], [3, 0, 3]]).diagnostics
    assert bad.repeated_faces.tolist() == [3] and bad.repeated_corners.tolist() == [9, 11]
    assert bad.duplicate_same.tolist() == [0, 1] and bad.duplicate_opposite.tolist() == [0, 1, 2]
    branch = Topology(5, [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    assert check(branch).branched_vertices.tolist() == [0, 1]
    assert branch.diagnostics.components[0].orientable is None
    p, t = pair()
    t[0] = t[0, ::-1]
    flip = Topology(4, t[:4])
    c = check(flip).components[0]
    assert c.orientable and not c.winding_consistent and len(flip.incidence.winding) == 3
    assert flip.measure(p[:4]).signed_volumes == (None,)
    # A strip with its ends identified after a half twist.
    mobius = Topology(6, [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [4, 5, 1], [5, 0, 1]])
    d = check(mobius)
    assert len(d.boundary_loops) == 1 and d.components[0].orientable is False


def test_frame_degeneracy():
    t = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    topo = Topology(5, t)
    t.fill(0)
    original = check(topo)
    for scale in [1e-6, 1.0, 1e6]:
        p = scale * np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.75, 1e-8, 0], [0.25, 0.5, 0]])
        a = topo.measure(p)
        assert a.zero.tolist() == [0] and a.near.tolist() == [1]
        p[2, 2] = scale
        b = topo.measure(p, near=0)
        assert not b.zero.size and not b.near.size and a.zero.tolist() == [0]
        assert topo.diagnostics is original


def test_relabel_defects():
    p, t = pair(True)
    t[1] = t[1, ::-1]
    t = np.vstack([t[:-1], t[3], t[3, ::-1]])
    ref = Topology(len(p), t)
    rng = np.random.default_rng(921)

    def partition(labels, ids):
        return {frozenset(ids[labels == i]) for i in set(labels)}

    for _ in range(10):
        vertex = rng.permutation(len(p))
        face = rng.permutation(len(t))
        shifts = rng.integers(0, 3, len(t))
        corner = (np.arange(3) + shifts[:, None]) % 3
        tri = vertex[t[face[:, None], corner]]
        q = Topology(len(p), tri)
        for name in ("duplicate_same", "duplicate_opposite", "repeated_faces"):
            assert set(face[getattr(q.diagnostics, name)]) == set(getattr(ref.diagnostics, name))
        assert np.array_equal(q.diagnostics.links[vertex], ref.diagnostics.links)
        for name in ("edge_components", "point_components"):
            assert partition(getattr(q.diagnostics, name), face) == partition(
                getattr(ref.diagnostics, name), np.arange(len(t))
            )
        for name in ("boundary", "nonmanifold", "winding"):

            def edges(x, mapping):
                return {tuple(sorted(e)) for e in mapping[x.edges[getattr(x, name)]]}

            assert edges(q.incidence, np.argsort(vertex)) == edges(ref.incidence, np.arange(len(p)))
        mapped = np.argsort(vertex)[q.incidence.edges[q.incidence.opposite]]
        expected = ref.incidence.edges[ref.incidence.opposite[face[:, None], corner]]
        np.testing.assert_array_equal(np.sort(mapped, axis=2), expected)


def test_many_incidents_keep_all_source_corners():
    n = 4096
    topo = Topology(3, np.tile([0, 1, 2], (n, 1)))
    d = topo.diagnostics
    assert len(topo.incidence.nonmanifold) == 3
    assert d.components[0].orientable is None and len(d.components) == 1
    assert d.duplicate_same.tolist() == list(range(n))
    assert len(topo.fans[0]) == n
    assert list(topo.fans[0][j][0] for j in range(n)) == list(range(0, 3 * n, 3))
    assert d.link_components.tolist() == [1, 1, 1]


def test_nonzero_skinny_face_survives_host_norm_and_product_rounding():
    topo = Topology(3, [[0, 1, 2]])
    eps = 2.0**-52
    for points, area in [
        ([[0, 0, 0], [1, 0, 0], [0.25, 1e-180, 0]], 5e-181),
        ([[0, 0, 0], [1 + eps, 1, 0], [1, 1 - eps, 0]], eps**2 / 2),
    ]:
        measurement = topo.measure(points)
        assert measurement.near.tolist() == [0] and not measurement.zero.size
        assert measurement.area[0] == area
    with pytest.raises(ValueError, match="rescale"):
        topo.measure([[0.0, 0, 0], [1e-200, 0, 0], [0, 1e-200, 0]])
