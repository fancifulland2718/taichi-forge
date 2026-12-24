import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_screen import Screen
from taichi_forge.geometry._terrain.heightfield_witness import CLUSTER, FINE, MULTIPLE, UNIQUE, WORK, ZERO, contacts

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def _check(w, index, p, r, expected):
    at = np.asarray(expected)
    offset = np.asarray(p) - at
    dist = np.linalg.norm(offset)
    axis = offset / dist
    assert w.usable[index]
    assert w.gap[index, 0] <= dist - r <= w.gap[index, 1]
    assert np.linalg.norm(w.point[index] - at) <= w.position_error[index]
    assert (
        2 * np.arcsin(np.linalg.norm(w.axis[index] - axis) * 0.5)
        <= w.angle_error[index]
    )
    assert np.linalg.norm(w.support[index] - (p - r * axis)) <= w.support_error[index]
    assert max(w.support_error[index], w.position_error[index]) <= FINE[0]
    assert w.gap[index, 1] - w.gap[index, 0] <= FINE[1]
    assert w.angle_error[index] <= FINE[2]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_valley_switch_and_multiple():
    f = Heightfield(np.tile(np.array([0.75, 0, 0.75], "f"), (2, 1)), (-1, 1), (-1, 1))
    screen = Screen(f)
    e = 2.0**-20
    q = np.array([[x, 0, 0.75, 0.625] for x in [0, e, 0, -e, e]], "f")
    for host in (False, True):
        w = contacts(screen, q, limits=FINE, host_only=host).check()
        np.testing.assert_array_equal(
            w.status, [MULTIPLE, UNIQUE, MULTIPLE, UNIQUE, UNIQUE]
        )
        assert np.isnan(w.axis[[0, 2]]).all() and np.isnan(w.support[[0, 2]]).all()
        assert abs(w.point[0, 0]) == pytest.approx(0.36)
        assert w.gap[0, 0] <= -0.025 <= w.gap[0, 1]
        for k in (1, 3, 4):
            p = q[k, :3].astype(float)
            axis = np.array([-0.6 * np.sign(p[0]), 0, 0.8])
            _check(w, k, p, 0.625, p - (0.6 - 0.6 * e) * axis)
        assert np.linalg.norm(w.support[1] - w.support[3]) > 0.74
    saddle = Screen(Heightfield(np.array([[1, -1], [-1, 1]], "f"), (0, 1), (0, 1)))
    t = contacts(saddle, np.array([[0.5, 0.5, 0.625, 0.625]], "f")).check()
    assert t.status[0] == MULTIPLE and np.isnan(t.axis).all()
    assert t.gap[0, 0] <= -0.125 <= t.gap[0, 1]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_seam_request_and_invalidation():
    f = Heightfield(np.zeros((2, 3), "f"), (-1, 1), (-1, 1))
    screen = Screen(f)
    q = np.array(
        [
            [0, 0, 0.2, 0.3],
            [0, 0, -0.1, 0.2],
            [0, 0, 0, 0.1],
            [0.3, 0, 0.25, 0.5],
            [2, 0, 0.02, 0.1],
            [0.1, 0, 0.9, 0.1],
        ],
        "f",
    )
    batch = contacts(screen, q, limits=FINE)
    w = batch.check()
    np.testing.assert_array_equal(w.ids, [0, 2, 3])
    assert w.raw[0] == CLUSTER
    _check(w, 0, q[0, :3], q[0, 3], [0, 0, 0])
    assert w.status[1] == ZERO and np.isnan(w.axis[1]).all()
    assert not contacts(screen, q, request=False).check().ids.size
    partial = contacts(
        screen,
        q[::-1],
        request=[True, True, True, False, True, True],
        cell_budget=1,
        review_budget=0,
    ).check()
    np.testing.assert_array_equal(partial.ids, [2, 5])
    assert partial.status[1] == WORK and np.isnan(partial.point[1]).all()
    fail = contacts(screen, q, cell_budget=0, patch_budget=0).check()
    assert np.all(fail.status == WORK) and np.isnan(fail.point).all()
    again = contacts(screen, q, cell_budget=0, review_budget=1).check()
    assert again.usable[0] and np.isnan(again.axis[1:]).all()
    assert np.isfinite(batch.check().axis[0]).all()
    f.replace(np.ones((2, 3), "f"), (-1, 1), (-1, 1))
    with pytest.raises(ValueError):
        batch.check()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_steep_offset_and_edge():
    f = Heightfield(np.tile(np.array([-4, 4], "f"), (2, 1)), (-1, 1), (-2, 2))
    p = np.array([0.125, 0.25, 0.75])
    axis = np.array([-4.0, 0.0, 1.0]) / np.sqrt(17.0)
    rows = np.array([[*p, 0.1], [1.0, 0, 4.0625, 0.1]], "f")
    w = contacts(Screen(f), rows, limits=FINE).check()
    _check(w, 0, p, float(rows[0, 3]), p - 0.25 / np.sqrt(17.0) * axis)
    _check(w, 1, rows[1, :3], float(rows[1, 3]), [1, 0, 4])
    assert abs(w.axis[1] @ axis) < 0.25
    np.testing.assert_allclose(w.weights @ f.vertices, w.point, atol=1.0e-14)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_curved_interior_and_support_work():
    # q lies on z=xy/2. The normal offset is dyadic and strict convexity
    # on this whole cell makes the stationary point the global minimizer.
    field = Heightfield(np.array([[0, 0], [0, 0.5]], "f"), (0, 1), (0, 1))
    screen = Screen(field)
    target = np.array([0.25, 0.75, 0.09375])
    center = target + 0.125 * np.array([-0.375, -0.125, 1])
    row = np.array([[*center, 0.1875]], "f")
    origin = center - np.array([0.0625, 0.0, 0.0])
    for host in (False, True):
        hit = contacts(screen, row, host_only=host, limits=FINE).check()
        assert hit.status[0] == UNIQUE
        _check(hit, 0, center, float(row[0, 3]), target)
        np.testing.assert_allclose(
            hit.weights @ field.vertices, hit.point, atol=1.0e-14
        )
        axis = hit.axis[0]
        tangent = np.cross(axis, [0.0, 1.0, 0.0])
        arm = hit.support[0] - origin
        rotation = np.array([0.01, -0.02, 0.03])
        for load in (axis, tangent):
            moment = np.cross(arm, load)
            assert moment @ rotation == pytest.approx(
                load @ np.cross(rotation, arm), abs=1.0e-14
            )
        assert np.linalg.norm(np.cross(hit.support[0] - hit.point[0], tangent)) > 0.01
