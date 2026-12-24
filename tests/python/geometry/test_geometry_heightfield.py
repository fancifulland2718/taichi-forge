import numpy as np
import pytest
import taichi_forge as ti
from numpy.polynomial import Polynomial as P
from taichi_forge.geometry._terrain.heightfield import Heightfield

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def _distance(h, q):
    """Independent unit-patch minimum from boundary and stationary points."""
    x, y, z = q[:3].astype(float)
    a, b, c, d = h.astype(float).ravel()
    v = P([0, 1])
    intercept = a - z + (c - a) * v
    slope = b - a + (a - b - c + d) * v
    num = x - intercept * slope
    den = 1 + slope * slope
    # Eliminate u by the horizontal stationarity equation.
    g = (v - y) * den**2 + ((c - a) * den + (a - b - c + d) * num) * (
        intercept * den + slope * num
    )
    candidates = [(np.clip(num(w) / den(w), 0, 1), w) for w in (0, 1)]
    for u in (0, 1):
        edge = intercept + u * slope
        m = edge.deriv()(0)
        candidates.append((u, np.clip((y - m * edge(0)) / (1 + m * m), 0, 1)))
    for root in g.roots():
        w = root.real
        if abs(root.imag) < 1e-9 and 0 < w < 1 and 0 < num(w) < den(w):
            candidates.append((num(w) / den(w), w))
    return (
        min(
            np.linalg.norm([u - x, w - y, intercept(w) + u * slope(w)])
            for u, w in candidates
        )
        - q[3]
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_saddle_and_finite_roots():
    h = np.array([[0, 0], [0, 1]], "f")
    terrain = Heightfield(h, (0, 1), (0, 1))
    xy = np.array([[0.5, 0.5], [1, 1], [2, 0.5]], "f")
    a = terrain.sample(xy).check()
    b = terrain.sample(xy, linear=True, clamp=True).check()
    assert a["height"][0] == 0.25 and b["height"][0] == 0
    np.testing.assert_equal(a["gradient"][0], [0.5, 0.5])
    assert a["height"][1] == 1 and np.isnan(a["height"][2])
    assert b["height"][2] == 0.5 and not b["covered"][2]
    r = np.array([[0, 0, z, 1, 1, 1, 0, 1] for z in (-0.125, -0.25, -0.375)], "f")
    hits = terrain.first(r).check()
    assert [q.kind for q in hits] == ["cross", "touch", "miss"]
    assert hits[0].t == pytest.approx(0.5 - np.sqrt(0.125))
    assert hits[1].t == 0.5 and hits[0].start_side == -1
    r[0, 6] = 0.5
    assert terrain.first(r).check()[0].t == pytest.approx(0.5 + np.sqrt(0.125))
    assert terrain.first(r, budget=0).check()[0].kind == "unknown"
    tri = terrain.triangles_on_device(r, ray=True).check()
    np.testing.assert_allclose(tri["value"], [0.875, 0.25, 0.375])
    vertical = np.array([[1, 1, 2, 0, 0, -1, 1, 1], [0, 0, 0, 1, 0, 0, 0, 1]], "f")
    assert [hit.kind for hit in terrain.first(vertical).check()] == [
        "endpoint",
        "level",
    ]
    ball = np.array([[0.5, 0.5, 0.35, 0.1]], "f")
    assert terrain.gaps(ball).check()[0].active()
    assert not terrain.gaps(ball, linear=True).check()[0].active()
    rng = np.random.default_rng(451)
    centers = rng.uniform(
        [-0.1, -0.1, -0.1, 0.02], [1.1, 1.1, 1.3, 0.4], (30, 4)
    ).astype("f")
    for q, gap in zip(centers, terrain.gaps(centers, tolerance=1.0e-7).check()):
        exact = _distance(h, q)
        assert gap.state == "bounded" and gap.upper - gap.lower < 1.01e-7
        assert gap.lower - 1e-14 <= exact <= gap.upper + 1e-14
        site = gap.sites[0]
        assert site.point[2] == pytest.approx(site.point[0] * site.point[1])
        assert np.linalg.norm(q[:3] - np.array(site.point)) - q[3] == pytest.approx(
            gap.upper, abs=1e-12
        )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_sloped_support_and_replacement():
    x = np.linspace(-1, 1, 33, dtype="f")
    h = np.tile(0.75 * x, (5, 1))
    terrain = Heightfield(h, (-1, 1), (-2, 2))
    q = np.array([[0, 0, 0.12, 0.1], [0, 0, -0.3, 0.1], [1.08, 0, 0.82, 0.1]], "f")
    for linear in (False, True):
        first, below, edge = terrain.gaps(q, linear=linear).check()
        assert first.active() and first.side == "above" and first.normal_valid
        assert first.upper == pytest.approx(-0.004, abs=1e-8)
        np.testing.assert_allclose(first.normal, [-0.6, 0, 0.8], atol=1e-7)
        np.testing.assert_allclose(first.sites[0].point, [0.0576, 0, 0.0432], atol=1e-7)
        assert below.side == "below" and below.active() is None
        assert edge.side == "outside" and edge.active() is None and edge.lower > 0
    assert terrain.gaps(q, budget=0).check()[0].state == "unknown"
    old = terrain.triangles_on_device(q)
    assert old.check()["value"][0] == pytest.approx(-0.004, abs=2.0e-7)
    with pytest.raises(ValueError):
        terrain.replace(h, (1, 1), (-2, 2))
    old.check()
    newer = terrain.replace(h, (-1, 1), (-2, 2), base=0.25)
    with pytest.raises(ValueError):
        old.check()
    assert newer.sample(q[:, :2]).check()["height"][0] == 0.25


@test_utils.test(arch=ARCHS, fast_math=False)
def test_neighbor_ties_and_scan():
    valley = np.tile(np.array([1, 0, 1], "f"), (2, 1))
    terrain = Heightfield(valley, (-1, 1), (-1, 1))
    q = np.array([[0, 0, 0.75, 0.2], [-0.2, 0, 0.75, 0.2], [0, 0, 0, 0.2]], "f")
    for linear in (False, True):
        tied, near, on = terrain.gaps(q, linear=linear).check()
        assert len(tied.sites) == 2 and not tied.normal_valid
        assert near.normal_valid and near.sites[0].cell == (0, 0)
        assert on.side == "on" and not on.normal_valid
    rng = np.random.default_rng(45)
    h = rng.uniform(-0.4, 0.4, (8, 11)).astype("f")
    terrain = Heightfield(h, (-1, 1), (-2, 2))
    q = rng.uniform([-1.1, -2.1, 0.4, 0], [1.1, 2.1, 0.6, 0.4], (96, 4)).astype("f")
    scan = terrain.triangles_on_device(q, scan=True).check()
    bvh = terrain.triangles_on_device(q).check()
    np.testing.assert_allclose(bvh["value"], scan["value"], atol=3e-7)
    exact = terrain.gaps(q, linear=True).check()
    np.testing.assert_allclose(bvh["value"], [r.upper for r in exact], atol=3e-7)
    assert any(
        r.sites[0].cell != tuple(c)
        for r, c in zip(exact, terrain.sample(q[:, :2], clamp=True).check()["cell"])
    )
    with pytest.raises(ValueError):
        terrain.first(np.zeros((1, 8), "f"))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_stored_extent_before_normalization():
    for left, right in ((-1, 0), (0, 1)):
        f = Heightfield(np.zeros((2, 2), "f"), (left, right), (left, right))
        a, b = np.float32(left), np.float32(right)
        values = np.array(
            [
                np.nextafter(a, a - np.float32(1)),
                a,
                np.nextafter(a, b),
                np.nextafter(b, a),
                b,
                np.nextafter(b, b + np.float32(1)),
                2.0**-60,
                -(2.0**-60),
            ],
            "f",
        )
        inside = (values >= a) & (values <= b)
        for xy in (
            np.column_stack((values, values * 0)),
            np.column_stack((values * 0, values)),
        ):
            for clamp in (False, True):
                sample = f.sample(xy, clamp=clamp).check()
                np.testing.assert_equal(sample["covered"], inside)
                np.testing.assert_equal(np.isfinite(sample["height"]), inside | clamp)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_sample_components_follow_query_order():
    heights = np.array([[0, 2, 4], [4, 6, 8], [8, 10, 12]], "f")
    field = Heightfield(heights, (0, 2), (0, 2))
    xy = np.array([[0.25, 0.5], [1.75, 0.75], [1, 2], [3, 1.5]], "f")
    for linear in (False, True):
        data = field.sample(xy, linear=linear, clamp=True).check()
        np.testing.assert_array_equal(data["height"], [2.5, 6.5, 10, 10])
        np.testing.assert_array_equal(data["gradient"], [[2, 4]] * 4)
        np.testing.assert_array_equal(data["covered"], [True, True, True, False])
        np.testing.assert_array_equal(data["cell"], [[0, 0], [0, 1], [1, 1], [1, 1]])
        np.testing.assert_array_equal(data["face"], [0, 3, 6, 7] if linear else [-1] * 4)
        first = (
            [[0.25, 0.25, 0.5, 0], [0, 0.25, 0.25, 0.5]]
            if linear
            else [[0.375, 0.125, 0.375, 0.125], [0.0625, 0.1875, 0.1875, 0.5625]]
        )
        np.testing.assert_array_equal(
            data["weights"], first + [[0, 0, 1, 0], [0, 0.5, 0, 0.5]]
        )
        outside = field.sample(xy[-1:], linear=linear).check()
        for name in ("height", "gradient", "weights"):
            assert np.isnan(outside[name]).all()
        np.testing.assert_array_equal(outside["cell"], [[-1, -1]])
        np.testing.assert_array_equal(outside["face"], [-1])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_repeated_sample_batches_keep_independent_results():
    h = np.array([[0, 1], [2, 3]], "f")
    field = Heightfield(h, (0, 1), (0, 1))
    xy = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], "f")
    xy.flags.writeable = False
    field.sample(xy).check()
    kept = field.sample(xy).check()
    saved = {name: values.copy() for name, values in kept.items()}
    flipped = field.sample(xy[::-1], linear=True).check()
    np.testing.assert_array_equal(flipped["height"], [3, 2, 1, 0])
    np.testing.assert_array_equal(flipped["face"], [1, 0, 0, 0])
    for rows in (xy[::2], xy[1::2], xy, xy):
        result = field.sample(rows).check()
        np.testing.assert_array_equal(result["height"], rows[:, 0] + 2 * rows[:, 1])
    for name, values in kept.items():
        np.testing.assert_array_equal(values, saved[name])
    replacement = field.replace(h + 1, (0, 1), (0, 1))
    with pytest.raises(ValueError, match="stale terrain"):
        field.sample(xy)
    np.testing.assert_array_equal(replacement.sample(xy).check()["height"], [1, 2, 3, 4])


@test_utils.test(arch=ti.cuda, fast_math=False, offline_cache=False)
def test_cuda_sample_recurrence_keeps_one_kernel_signature():
    field = Heightfield(np.array([[0, 1], [2, 3]], "f"), (0, 1), (0, 1))
    rows = np.array([[0, 0], [1, 0], [0, 1]], "f")
    field.sample(rows).check()
    compiled = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert field._sample_buffers is None

    field.sample(rows).check()
    retained = field._sample_buffers
    assert retained is not None
    flipped = field.sample(rows[::-1]).check()
    assert field._sample_buffers is retained
    np.testing.assert_array_equal(flipped["height"], [2, 1, 0])

    smaller = field.sample(rows[:1]).check()
    np.testing.assert_array_equal(smaller["height"], [0])
    assert field._sample_buffers is None
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == compiled
