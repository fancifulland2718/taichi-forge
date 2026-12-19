"""Occupied distances to packed vertices, including ambiguous contact."""

from itertools import permutations

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.compound import (
    CLEAR,
    HIT,
    UNKNOWN,
    Compound,
    _pack,
)
from taichi_forge.geometry._collision.compound_exact import source_witness
from taichi_forge.geometry._core.capabilities import has_f64
from taichi_forge.geometry._processing.acd import Piece

from benchmarks.geometry_acd_cross_projection import sample
from benchmarks.geometry_convex_partition import extrude
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def box(lo=-1, hi=1, half=1):
    x, t = extrude([(lo, -1), (hi, -1), (hi, 1), (lo, 1)], [(0, 1, 2, 3)], half)
    return Piece(x.astype("f"), t, (), ())


def test_admission():
    p = box()
    v = p.vertices.copy()
    v[6] *= 0.5
    with pytest.raises(ValueError):
        _pack([Piece(v, p.triangles, (), ())])
    with pytest.raises(ValueError):
        _pack([Piece(p.vertices, p.triangles[:-1], (), ())])
    with pytest.raises(TypeError):
        _pack([Piece(v.astype(float), p.triangles, (), ())])


def native():
    if not has_f64():
        pytest.skip("compound certification requires native f64")


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_four_points():
    native()
    x, q, r = sample()
    rows = np.array(
        [[*q, r, 0], [0.00020799999765586108, -5.3000225307187065e-05, 0.006687125191092491, 0.007021522149443626, 0]],
        "f",
    )
    faces = np.array([[1, 3, 0], [2, 0, 3], [2, 1, 0], [2, 3, 1]], "i")
    for k, order in enumerate(permutations(range(4))):
        perm = list(order)
        t = np.argsort(perm)[faces[perm]]
        t = np.roll(t, k % 3, axis=1)
        body = Compound([Piece(x[perm], t, (), ())], 2)
        assert np.all(body.overlaps(rows).state == HIT)
        for scan in (False, True):
            h = body.nearest(rows, scan=scan)
            assert np.all(h.state == HIT) and not h.refined.any()
            assert np.all(h.normal_valid)
            assert (h.weights > 0).all()
            np.testing.assert_array_equal(h.weights.sum(1), 1.0)
            for i, row in enumerate(rows):
                face, w, n, d2 = source_witness(x[perm], t, row[:3])
                assert h.triangle[i] == face and h.lower2[i] <= d2 <= h.upper2[i]
                np.testing.assert_allclose(h.weights[i], w, atol=1e-12)
                np.testing.assert_allclose(h.normal[i], n, atol=1e-12)
                np.testing.assert_allclose(h.point[i], w @ x[perm][t[face]], atol=1e-14)
                assert abs((np.sqrt(d2) - row[3]) * 1e6 - [-1.071130, -0.740029][i]) < 1e-5


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_seam_threshold_and_budget():
    native()
    u = Compound([box(-1, 0), box(0, 1)], 10)
    rows = np.array(
        [
            [0, 0, 0, 0, 0],
            [-0.25, 0, 0, 0, 0],
            [2, 0, 0, 0.75, 0.25],
            [2, 0, 0, np.nextafter(np.float32(1), np.float32(0)), 0],
            [2, 0, 0, np.nextafter(np.float32(1), np.float32(2)), 0],
            [0, 0, 2, 2, 0],
            [2, 2, 1, 1, 0],
            [2, 2, 2, 2, 0],
            [1, 1, 1, 0, 0],
        ],
        "f",
    )
    raw = u.nearest(rows)
    np.testing.assert_array_equal(raw.state, [UNKNOWN, HIT, UNKNOWN, CLEAR, HIT, HIT, CLEAR, HIT, UNKNOWN])
    np.testing.assert_array_equal(raw.membership[:3], [UNKNOWN, HIT, CLEAR])
    assert raw.triangle[1] == -1 and raw.ambiguous[5]
    assert not raw.normal_valid[[0, 1, 5, 8]].any()
    assert raw.normal_valid[6] and raw.normal_valid[7]
    np.testing.assert_allclose(raw.normal[6], [2**-0.5, 2**-0.5, 0], atol=1e-12)
    np.testing.assert_allclose(raw.normal[7], np.full(3, 3**-0.5), atol=1e-12)
    for query in (u.nearest, u.overlaps):
        one = query(rows, exact_budget=1)
        assert one.state[0] == HIT and one.state[2] == UNKNOWN and one.refined.sum() == 1
        np.testing.assert_array_equal(query(rows, exact_budget=9).state, [1, 1, 1, 0, 1, 1, 0, 1, 1])
    h = u.nearest(rows, exact_budget=9)
    np.testing.assert_array_equal(h.membership[:3], [HIT, HIT, CLEAR])
    assert h.upper2[0] == 0 and h.ambiguous[0] and h.triangle[0] == -1
    assert not h.normal_valid[0] and h.normal_valid[2]
    expected = np.array([0, 0, 1, 1, 1, 1, 2, 3, 0])
    assert np.all((h.lower2 <= expected) & (h.upper2 >= expected))
    # The shared cut through the center is absent on the source shell.
    s = box()
    _, _, _, d2 = source_witness(s.vertices, s.triangles, h.point[0])
    assert d2 == 1
    with pytest.raises(ValueError):
        u.overlaps(-rows)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_poses_scale_and_quantization():
    native()
    for scale in (2.0**-14, 1.0, 2.0**12):
        p = box()
        poses = np.broadcast_to(np.eye(3, 4, dtype="f"), (2, 3, 4)).copy()
        poses[1, :, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        poses[1, :, 3] = [8 * scale, 0, 0]
        u = Compound([Piece(p.vertices * scale, p.triangles, (), ())], 2, poses)
        q = np.array([[9.5, 0, 0, 0.75, 0], [1.5, 0, 0, 0.25, 0]], "f") * scale
        h = u.nearest(q)
        np.testing.assert_array_equal(h.state, [HIT, CLEAR])
        np.testing.assert_array_equal(h.instance, [1, 0])
        assert h.visited[1] == 1 and h.visited[0] == 2
        np.testing.assert_allclose(h.point[:, 0], np.array([9, 1]) * scale)
        poses[1] = poses[0]
        u.update(poses)
        assert u.nearest(q).ambiguous.all()
        assert not h.ambiguous.any()
        poses[0, 0, 0] = -1
        with pytest.raises(ValueError):
            u.update(poses)
    pose = np.eye(3, 4, dtype="f")[None]
    pose[0, 0, 3] = 2**25
    a = Compound([box(half=2.0**-30)], 2, pose)
    rows = np.array([[2**25 + 1.5, 0, 0, 0, 0], [2**25 + 4, 0, 0, 1, 2]], "f")
    assert rows[0, 0] == 2**25
    h = a.nearest(rows, exact_budget=2)
    assert h.upper2[0] == 0 and h.state[1] == HIT and h.lower2[1] <= 9 <= h.upper2[1]
    assert h.point[1, 0] == 2**25 + 1


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_parallel_min_and_unknown():
    native()
    poses = np.broadcast_to(np.eye(3, 4, dtype="f"), (4, 3, 4)).copy()
    poses[:, 0, 3] = [0, 6, 10, 14]
    q = np.array([[2, 0, 0, 1, 0], [2, 0, 0, 5, 0], [8, 0, 0, 1, 0], [14, 0, 0, 0, 0], [4, 0, 0, 0, 0]], "f")
    parts = [box()]
    serial = Compound(parts, len(q), poses).nearest(q, scan=True)
    # At x=2 and r=5 the final worker is clear. At x=8 two are unresolved.
    for workers in (2, 3, 4):
        u = Compound(parts, len(q), poses, workers=workers)
        result = u.nearest(q)
        assert np.array_equal(result.state, serial.state)
        np.testing.assert_array_equal(result.state, [UNKNOWN, HIT, UNKNOWN, HIT, CLEAR])
        np.testing.assert_array_equal(result.ambiguous, [False, False, True, False, False])
        np.testing.assert_array_equal(result.instance, serial.instance)
        np.testing.assert_array_equal(u.overlaps(q).state, result.state)
        np.testing.assert_array_equal(u.overlaps(q, exact_budget=1).state, [HIT, HIT, UNKNOWN, HIT, CLEAR])
        np.testing.assert_array_equal(u.nearest(q, exact_budget=8).state, [HIT, HIT, HIT, HIT, CLEAR])
        bad = q.copy()
        bad.view(np.uint32)[0, 0] = 1
        with pytest.raises(ValueError):
            u.nearest(bad)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_partial_batch_snapshots():
    native()
    parts = [box(-1, 0), box(0, 1)]
    q = np.array(
        [[0, 0, 0, 0, 0], [2, 0, 0, 0.75, 0.25], [-0.25, 0, 0, 0, 0], [3, 0, 0, 0, 0], [2, 2, 2, 2, 0]],
        "f",
    )
    before = q.copy()
    q.flags.writeable = False
    for workers in (1, 2):
        tight = Compound(parts, len(q), workers=workers)
        body = Compound(parts, 16384, workers=workers)
        full = np.tile(q[3], (body.capacity, 1))
        old = body.nearest(full)
        old_points = old.point.copy()
        first = body.nearest(q, exact_budget=1)
        np.testing.assert_array_equal(first.refined, [True, False, False, False, False])
        for rows, budget in ((q, 0), (q[::-1], 1), (q[:1], 1)):
            for method in ("nearest", "overlaps"):
                expected = getattr(tight, method)(rows, exact_budget=budget)
                actual = getattr(body, method)(rows, exact_budget=budget)
                for name, value in vars(expected).items():
                    np.testing.assert_array_equal(getattr(actual, name), value)
        body.nearest(np.tile(q[2], (body.capacity, 1)))
        np.testing.assert_array_equal(old.state, CLEAR)
        np.testing.assert_array_equal(old.point, old_points)
        for name, value in vars(tight.nearest(q, exact_budget=1)).items():
            np.testing.assert_array_equal(getattr(first, name), value)
        np.testing.assert_array_equal(q, before)
