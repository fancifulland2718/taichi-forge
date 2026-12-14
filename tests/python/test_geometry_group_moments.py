import math

import numpy as np
import pytest

from benchmarks.geometry_group_moments import couple, summarize


def test_independent_missing_channels():
    c = np.zeros((1, 3))
    x = np.array([[-0.25, 0, 0], [0.25, 0, 0], [0, 0, 0]])
    f = np.array([[-1, 0, 0], [1, 0, 0], [0, 0, 0]])
    for load, torque, work in ((f[:, [1, 0, 2]], [0, 0, 0.5], 0), (f, [0, 0, 0], 0.5)):
        _, total, d = summarize([0, 0, 0], c, x, load, tensor=True)
        np.testing.assert_array_equal(total, 0)
        np.testing.assert_array_equal(couple(d)[0], torque)
        assert d[0, 0, 0] == work
    load = np.array([[1.0, 0, 0], [1, 0, 0], [-2, 0, 0]])
    _, total, d = summarize([0, 0, 0], c, x, load, tensor=True)
    np.testing.assert_array_equal(total, 0)
    np.testing.assert_array_equal(d, 0)
    assert load[:, 0] @ (x[:, 0] ** 2) == 0.125


def test_tilted_window():
    # Orthonormal frame on an oblique plane. Both depths
    # matter, while each upper window edge remains exclusive.
    u = np.array([0.6, 0.8, 0.0])
    v = np.array([0.0, 0.0, 1.0])
    n = np.cross(u, v)
    origin = np.array([2.0, -1.0, 3.0])
    local = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.75, 0.5, -0.25],
            [0.75, 0.5, 0.5],
            [1.5, 0.5, 0],
            [0.2, 1.5, 0],
            [0.0, -0.25, 0],
        ]
    )
    # Membership comes from half-open local window coordinates.
    valid = ((local[:, :2] >= 0) & (local[:, :2] < 1.5)).all(1)
    np.testing.assert_array_equal(valid, [1, 1, 1, 0, 0, 0])
    ij = np.floor(local[valid, :2] / 0.75).astype("i")
    group = ij[:, 0] + 2 * ij[:, 1]
    centers = origin + 0.75 * np.array(
        [[0.5, 0.5], [1.5, 0.5], [0.5, 1.5], [1.5, 1.5]]
    ) @ np.array([u, v])
    x = origin + local[valid] @ np.array([u, v, n])
    f = np.array([[0.17, -0.1, 0.2], [0.75, 1, -0.25], [-0.75, -1, 0.25]])
    ids, F, D = summarize(group, centers, x, f, tensor=True)
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_array_equal(F[1], 0)
    assert np.linalg.norm(couple(D)[1]) > 0
    for order in ([0, 1, 2], [2, 0, 1]):
        key, result, tau = summarize(group[order], centers, x[order], f[order])
        np.testing.assert_array_equal(key, ids)
        np.testing.assert_allclose(result, F)
        np.testing.assert_allclose(tau, couple(D), atol=2e-15)
    for o in (origin, np.array([-0.3, 0.4, 0.7])):
        exact = np.cross(x - o, f).sum(0)
        np.testing.assert_allclose(
            (np.cross(centers[ids] - o, F) + tau).sum(0), exact, atol=1e-15
        )
        spin = np.array([0.3, -0.7, 0.1])
        assert np.isclose(spin @ exact, np.sum(f * np.cross(spin, x - o)))
    rng = np.random.default_rng(56)
    a = rng.normal(size=(2, 3))
    b = rng.normal(size=(2, 3, 3))
    for gradient in (b, b + b.swapaxes(1, 2)):
        direct = math.fsum(
            float(force @ (a[k] + gradient[k] @ (p - centers[k])))
            for k, p, force in zip(group, x, f)
        )
        np.testing.assert_allclose(
            (F * a).sum() + (D * gradient).sum(), direct, rtol=0, atol=2e-15
        )


def test_empty_invalid_and_rounding():
    x = np.zeros((0, 3))
    ids, F, D = summarize(np.array([], "i"), x, x, x, tensor=True)
    assert len(ids) == 0 and F.shape == (0, 3) and D.shape == (0, 3, 3)
    with pytest.raises(ValueError):
        summarize([-1], np.zeros((1, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    f = np.array([[1.0, 0, 0], [2**-25, 0, 0], [-1, 0, 0], [0.1, 0, 0]])
    _, F, _ = summarize([0, 0, 0, 0], np.zeros((1, 3)), np.zeros((4, 3)), f)
    expected = math.fsum(f[:, 0])
    assert F[0, 0] == expected
    assert float(F.astype("f")[0, 0]) != expected


def test_shared_point_preserves_one_load_and_two_arm_conventions():
    # The first node is constrained. Its load is still in the accounting.
    nodes = np.array([[-1.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    weights = np.array([0.25, 0.25, 0.5])
    offset = np.array([0.0, 0, -0.2])
    point = weights @ nodes + offset
    load = np.array([0.0, 1.0, 2.0])
    rows = weights[:, None] * load
    sites = np.broadcast_to(point, nodes.shape)
    centers = np.array([[1.0, 0.375, 0.0]])
    groups = [0, 0, 0]
    _, F, site = summarize(groups, centers, sites, rows, tensor=True)
    _, _, node = summarize(groups, centers, nodes, rows, tensor=True)
    np.testing.assert_array_equal(F[0], load)
    np.testing.assert_allclose(
        couple(site - node)[0], np.cross(offset, load), atol=1e-15
    )
    np.testing.assert_allclose(
        couple(node)[0], np.cross(weights @ nodes - centers[0], load)
    )
    # Prescribed zero displacement at node 0 removes its work, not its force.
    u = np.array([[0.0, 0, 0], [0.2, -0.1, 0.3], [0, 0.1, 0.2]])
    np.testing.assert_allclose(np.sum(rows * u), load @ (weights @ u))
    assert not np.array_equal(rows[1:].sum(0), load)
