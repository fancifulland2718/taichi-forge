import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_segment import segments

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def _ridge(double=False):
    x = np.linspace(-1, 1, 17, dtype="f")
    h = np.maximum(0, 0.125 - np.abs(x - 0.25))
    if double:
        h += h[::-1].copy()
    return Heightfield(np.tile(h, (17, 1)), (-1, 1), (-1, 1))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_missed_middle_and_separate_ridges():
    field = _ridge()
    q = np.array([[-0.5, 0, 0.1875, 0.5, 0, 0.1875, 5 / 64]], "f")
    balls = np.array([[x, 0, 0.1875, 5 / 64] for x in (-0.5, 0.5, 0)], "f")
    for b in field.gaps(balls).check():
        assert b.lower <= 0.109375 <= b.upper
    for linear in (False, True):
        r = segments(field, q, linear=linear, witness=True).check()[0]
        w = r.witness
        assert r.lower <= -0.015625 <= r.upper and r.active()
        assert w.location == "unique" and w.t_range == (0.75, 0.75)
        np.testing.assert_allclose(w.terrain, [0.25, 0, 0.125])
        np.testing.assert_allclose(w.axis, [0, 0, 1])
        np.testing.assert_allclose(w.support, [0.25, 0, 0.109375])
        assert w.point_error < 1.0e-10 and w.angle_error < 1.0e-10
    pair = segments(_ridge(True), q, witness=True).check()[0].witness
    assert pair.location == "multiple" and pair.t_range == (0.25, 0.75)
    assert pair.axis == (0.0, 0.0, 1.0) and pair.point_error >= 0.5


@test_utils.test(arch=ARCHS, fast_math=False)
def test_axis_direction_does_not_fix_application_point():
    f = Heightfield(np.zeros((3, 5), "f"), (-1, 1), (-1, 1))
    q = np.array(
        [
            [-1, 0, 0.25, 1, 0, 0.25, 0.25],
            [-0.5, 0.125, 0.5, 0.5, 0, 0.125, 0.25],
            [1, 0, 0.25, 1, 0, 0.25, 0.5],
            [1.25, 0, 0.25, 2, 0, 0.25, 0.1],
            [-0.5, 0, -0.25, 0.5, 0, -0.25, 0.05],
            [0, 0, 0, 0.5, 0, 0, 0.01],
        ],
        "f",
    )
    batch = segments(f, q, witness=True)
    r = batch.check()
    assert r[0].active() and r[0].witness.location == "continuous"
    assert r[0].witness.t_range == (0.0, 1.0) and r[0].witness.axis == (0.0, 0.0, 1.0)
    assert r[1].witness.t == 1 and r[1].witness.location == "unique"
    ball = f.gaps(q[2:3, [0, 1, 2, 6]]).check()[0]
    assert (r[2].lower, r[2].upper) == (ball.lower, ball.upper)
    assert r[2].witness.t == 0 and r[2].witness.axis == ball.normal
    assert [s.side for s in r[3:]] == ["outside", "below", "touching"]
    assert all(s.witness is None and s.active(0.01) is None for s in r[3:])
    assert r[3].lower <= np.sqrt(0.125) - float(q[3, 6]) <= r[3].upper
    rev = segments(f, q[::-1][:, [3, 4, 5, 0, 1, 2, 6]], witness=True).check()[::-1]
    for k in (0, 1):
        assert rev[k].witness.t == 1 - r[k].witness.t
        assert rev[k].witness.terrain == r[k].witness.terrain
    failed = segments(f, q[:1], budget=1, witness=True).check()[0]
    assert failed.active() is None and np.isinf(failed.upper) and failed.witness is None
    f.replace(np.ones((2, 2), "f"), (-1, 1), (-1, 1))
    with pytest.raises(ValueError):
        batch.check()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_interior_quadratic_and_twisted_minimum():
    # Along y=1-x, xy reaches its maximum strictly between the endpoints.
    f = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
    q = np.array([[0, 1, z, 1, 0, z, 0.0625] for z in (0.125, 0.25, 0.375)], "f")
    crossed, touched, clear = segments(f, q, witness=True).check()
    assert crossed.side == "crossing" and touched.side == "touching"
    assert all(
        r.lower == r.upper == -0.0625 and r.active() is None and r.witness is None
        for r in (crossed, touched)
    )
    assert clear.side == "above" and not clear.active()
    assert segments(f, q[:1], linear=True).check()[0].side == "above"
    # The segment is parallel to (1,-1,0). At its midpoint, q*=(.5,.5,.25)
    # has a normal offset of (-1,-1,2)/16. The normal component of any
    # chord through q* is proportional to du*dv. Its linear part vanishes.
    row = np.array([[0.3125, 0.5625, 0.375, 0.5625, 0.3125, 0.375, 0.16]], "f")
    r = segments(f, row, witness=True, tolerance=1.0e-10).check()[0]
    dist = np.sqrt(6) / 16
    assert r.lower <= dist - row[0, 6] <= r.upper
    w = r.witness
    assert w.t_range[0] <= 0.5 <= w.t_range[1]
    assert (
        np.linalg.norm(np.array(w.terrain) - 0.5 * np.array([1, 1, 0.5]))
        <= w.point_error
    )
    assert (
        w.axis
        and np.linalg.norm(np.asarray(w.axis) - np.array([-1, -1, 2]) / np.sqrt(6))
        <= w.angle_error
    )
    np.testing.assert_allclose(
        np.asarray(w.weights) @ f.vertices, w.terrain, atol=1e-14
    )
