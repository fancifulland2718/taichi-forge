import numpy as np
import pytest
from taichi_forge.geometry._processing.acd import Piece
from taichi_forge.geometry._collision.compound import CLEAR, HIT, Compound
from taichi_forge.geometry._collision.contact_patch import contact_regions

from benchmarks.geometry_convex_pairs import axial, identity_maps, prism
from tests import test_utils
from tests.python.geometry.test_geometry_convex_pairs import ARCHS, box


def test_invalid_patch_budget():
    with pytest.raises(ValueError):
        contact_regions(None, None, [[0, 0]], patch_budget=-1)


def reconstruct(f, piece, pose):
    vertices = piece.vertices.astype(float)[piece.triangles[f.triangles]]
    assert f.weights.min() >= 0
    np.testing.assert_allclose(f.weights.sum(1), 1, rtol=0, atol=2e-15)
    points = np.einsum("ij,ijk->ik", f.weights, vertices)
    np.testing.assert_allclose(points @ pose[:, :3].T + pose[:, 3], f.world, rtol=0, atol=2e-14)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_exit_containment_ties_and_margin():
    poses = identity_maps(6)
    poses[:, 0, 3] = [3, 6, 6.25, 0, 5.999, 6.001]
    a, b = Compound([box((5, 5, 5))], 1), Compound([box()], 1, poses)
    pairs = np.column_stack([np.zeros(len(poses), "i"), np.arange(len(poses))])
    h, r = contact_regions(a, b, pairs, patch_budget=6, distance_budget=6, margins=np.array([0, 0, 0.25, 0, 0, 0], "f"))
    assert list(h.state) == [HIT, HIT, HIT, HIT, HIT, CLEAR]
    assert [v.status for v in r] == ["contact", "contact", "separated", "contact", "contact", "separated"]
    patch = r[0].patches[0]
    assert patch.depth == 3 and patch.directions == ((1, 0, 0),)
    np.testing.assert_array_equal(patch.translation, [3, 0, 0])
    assert len(patch.gaps) == 4 and (patch.gaps == -3).all()
    np.testing.assert_array_equal(patch.a.world, patch.b.world + patch.translation)
    assert r[1].patches[0].depth == 0 and r[1].required == 4
    assert len(r[3].patches[0].directions) == 6
    assert h.lower[2] == 0.25 and np.linalg.norm(h.point_a[2] - h.point_b[2]) == 0.25
    assert not r[2].patches
    rev = contact_regions(b, a, [[0, 0]], patch_budget=1)[1][0].patches[0]
    np.testing.assert_array_equal(rev.translation, -patch.translation)
    poses[0, 0, 3] = 7
    b.update(poses)
    assert contact_regions(a, b, [[0, 0]], patch_budget=0)[1][0].status == "separated"


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_rotated_support_does_not_fill_the_rectangle():
    large = box((5, 5, 5))
    xy = 0.75 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    poses = axial(np.array([0.0, 30.0, 45.0]), 0, 5.745)
    a = Compound([large], 1)
    rows = [[0, 0], [0, 1], [0, 2]]
    for shift in (0, 1):
        small = prism(np.roll(xy, shift, axis=0), 0.75)
        b = Compound([small], 1, poses)
        _, r = contact_regions(a, b, rows, patch_budget=3)
        for p, row in zip(poses, r):
            assert row.required == 4
            patch = row.patches[0]
            reconstruct(patch.a, large, identity_maps(1)[0])
            reconstruct(patch.b, small, p)
            np.testing.assert_allclose(patch.a.world - patch.translation, patch.b.world, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(patch.normal, [0, 0, 1])
            actual = patch.a.world[:, :2]
            expected = xy @ p[:2, :2].T
            np.testing.assert_allclose(np.linalg.norm(actual[:, None] - expected, axis=2).min(1), 0, atol=1e-14)
            if p[1, 0] == 0.5:
                u = actual[:, 0].max()
                assert u * p[0, 0] - 0.75 == pytest.approx(0.13725953, abs=1e-7)
        _, bad = contact_regions(a, b, rows, patch_budget=1, max_points=3)
        assert [v.status for v in bad] == ["capacity", "budget", "budget"]
        assert bad[0].required == 4 and all(not v.patches for v in bad)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_split_face_line_point_and_large_offset():
    pieces = [box((1, 1, 1), (-1, 0, 0)), box((1, 1, 1), (1, 0, 0))]
    p = identity_maps(3)
    p[:, :, 3] = [[0, 0, 1.75], [0, 2, 2], [3, 2, 2]]
    a = Compound(pieces, 1)
    b = Compound([box()], 1, p)
    ix = [[0, j] for j in range(3)]
    _, r = contact_regions(a, b, ix, patch_budget=3)
    assert [v.required for v in r] == [8, 4, 1]
    assert [v.a.block for v in r[0].patches] == [0, 1]
    assert all(len(v.gaps) == 2 for v in r[1].patches)
    assert len(r[2].patches[0].directions) == 3
    assert contact_regions(a, b, ix, patch_budget=1, max_points=7)[1][0].status == "capacity"
    # Anchors may round to the same world position. Keep local identity and depth.
    q = identity_maps(1)
    q[:, :, 3] = 2.0**40
    q[:, :, :3] *= 2.0**-20
    a.update(q)
    b.update(np.repeat(q, 3, axis=0))
    _, r = contact_regions(a, b, [[0, 0]], patch_budget=1)
    assert [v.depth for v in r[0].patches] == [2.0**-20] * 2
    for v in r[0].patches:
        assert np.all(v.gaps == -(2.0**-20)) and np.array_equal(v.a.world, v.b.world)
    with pytest.raises(ValueError):
        Compound([Piece(pieces[0].vertices, pieces[0].triangles[:-1], (), ())], 1)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_near_parallel_thin_support_and_wedge():
    a = Compound([box((2, 2, 1))], 1)
    p = identity_maps(2)
    p[:, 2, 3] = 1
    p[:, 2, 0] = 2.0**-24
    p[1, 2, 1] = 2.0**-25
    b = Compound([box((1, 1, 2.0**-21))], 1, p)
    _, r = contact_regions(a, b, [[0, 0], [0, 1]], patch_budget=2)
    assert [v.required for v in r] == [2, 1]
    for k, row in enumerate(r):
        v = row.patches[0]
        assert v.depth == 2.0**-21 + 2.0**-24 + k * 2.0**-25
        np.testing.assert_array_equal(v.normal, [0, 0, 1])
        assert (v.a.world[:, 0] == -1).all()
