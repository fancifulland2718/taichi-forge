import numpy as np
import pytest
import taichi_forge as ti

from tests.python.geometry.test_geometry_topology import pair

Topology = ti.geometry.SurfaceTopology


@pytest.mark.parametrize("gap,shift,count", [(0, 0, 7), (2**-15, 0, 8), (2**-15, 1024, 7), (2**-12, 1024, 8)])
def test_equal_keys_and_layer_barriers(gap, shift, count):
    p, t = pair(False, gap, shift)
    original = p.copy()
    topo = Topology(8, t)
    layers = np.repeat([1, 2], 4)
    a = topo.exact_f32(p, layers=layers)
    b = topo.exact_f32(p, groups=layers + 2**60, layers=layers)
    assert len(b.positions) == 8 and not b.cross_layer.size
    assert len(a.positions) == count
    assert len(a.quantized_merges) == int(count == 7 and gap != 0)
    if count == 7:
        assert a.cross_layer.tolist() == [a.old_to_new[0]]
        assert a.affected_layers.tolist() == [1, 2]
        assert a.affected_vertices.tolist() == [0, 4]
        assert a.affected_faces.tolist() == [1, 2, 3, 5, 6, 7]
        assert a.changes.link_changes.tolist() == [0, 4]
        np.testing.assert_array_equal(a.changes.vertex_after[[0, 4]], 0.0)
        np.testing.assert_allclose(a.changes.vertex_before[0], [-np.pi / 2] * 3)
        np.testing.assert_allclose(a.changes.vertex_before[4], [np.pi / 2] * 3)
    else:
        assert not a.affected_vertices.size and not a.changes.link_changes.size
    np.testing.assert_array_equal(topo.triangles, t)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(a.positions[a.old_to_new], p.astype("f"))
    offsets, rows = a.new_to_old
    for j in range(count):
        np.testing.assert_array_equal(rows[offsets[j] : offsets[j + 1]], np.flatnonzero(a.old_to_new == j))
    assert not a.old_to_new.flags.writeable
    p[:] = 0
    assert len(a.positions) == count and len(topo.exact_f32(p).positions) == 1


def test_collapse_and_double_layer():
    p = np.array([[1024.0, 0, 0], [1024.0 + 2**-15, 0, 0], [1024.0, 1, 0]])
    a = Topology(3, [[0, 1, 2]]).exact_f32(p)
    assert a.changes.new_zero.tolist() == [0] and a.changes.new_repeated.tolist() == [0]
    assert a.topology.triangles.shape == (1, 3)
    x = np.vstack([np.eye(3), np.eye(3)])
    t = np.array([[0, 1, 2], [3, 5, 4]])
    topo = Topology(6, t)
    bad = topo.exact_f32(x, layers=[0, 0, 0, 1, 1, 1])
    assert len(bad.cross_layer) == 3
    assert bad.topology.diagnostics.duplicate_opposite.tolist() == [0, 1]
    np.testing.assert_allclose(bad.changes.edge_after, 0)
    np.testing.assert_allclose(bad.changes.vertex_after, 0)
    assert (np.linalg.norm(bad.changes.edge_before, axis=2) > 0).all()
    assert topo.incidence.edges.shape == (6, 2)
    with pytest.raises(ValueError):
        topo.exact_f32(x, groups=[1, 1])


def test_restore_charts_and_relabel():
    d = ti.geometry.SurfaceData.cylinder(1, 0.5, 8)
    rows = d.render.rows
    ids = d.render.indices
    # This consumer has actual source metadata and needs no coordinate matching.
    np.testing.assert_array_equal(rows[ids], np.stack((d.triangles, d.uv_indices, d.normal_indices), axis=-1))
    p = d.positions[rows[:, 0]]
    topo = Topology(len(p), ids)
    assert topo.incidence.boundary.size == 66
    a = topo.exact_f32(p)
    assert len(a.positions) == len(d.positions) and not a.topology.incidence.boundary.size
    assert a.topology.diagnostics.components[0].euler == 2
    assert len(a.changes.link_changes) > 0
    rng = np.random.default_rng(82)
    v = rng.permutation(len(p))
    f = rng.permutation(len(ids))
    k = (np.arange(3) + rng.integers(0, 3, (len(f), 1))) % 3
    source = 3 * f[:, None] + k
    new = v[ids.ravel()[source]]
    b = Topology(len(p), new).exact_f32(p[np.argsort(v)] * 8.0)
    np.testing.assert_array_equal(b.old_to_new[v], a.old_to_new)
    np.testing.assert_array_equal(b.topology.triangles, a.topology.triangles.ravel()[source])
    np.testing.assert_array_equal(np.sort(source.ravel()[b.affected_corners]), a.affected_corners)
    np.testing.assert_allclose(b.changes.vertex_after[v], a.changes.vertex_after, atol=1e-12)
