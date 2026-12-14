from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti


represent = run_path(str(Path(ti.__file__).parent / "examples/features/volume_representatives.py"))["represent"]


def test_ring_and_group_second_moment_loss():
    rng = np.random.default_rng(13097)
    p = rng.normal(size=(49, 3)).astype("f")
    p[np.linalg.norm(p[:, :2], axis=1) < 0.75, 0] = 1
    p = np.vstack([p, -p]).astype(float)
    w = np.tile(rng.uniform(0.1, 0.2, len(p) // 2), 2)
    valid = lambda q: np.linalg.norm(q[:, :2], axis=1) > 0.5
    assert not valid(np.average(p, weights=w, axis=0)[None])[0]
    for order in (np.arange(len(w)), rng.permutation(len(w))):
        a = represent(p[order], w[order], valid)
        assert 2 <= len(a.weights) <= 4 and np.all(a.weights > 0)
        assert valid(a.positions).all()
        np.testing.assert_array_equal(a.positions, p[order[a.rows]])
        assert a.weights.sum() == pytest.approx(w.sum(), rel=2e-13)
        np.testing.assert_allclose(a.weights @ a.positions, w @ p, atol=1e-12)
        b = represent(p[order], w[order], valid)
        np.testing.assert_array_equal(a.rows, b.rows)
        np.testing.assert_array_equal(a.weights, b.weights)
    # Choose a group where the centroid is allowed. About any fixed origin
    # the omitted covariance gives exactly the lost rotational energy.
    x = p + [2, -4, 1]
    single = represent(x, w, lambda y: y[:, 1] < 1)
    assert single.rows is None
    c = np.average(x, axis=0, weights=w)
    np.testing.assert_array_equal(single.positions, c[None].astype("f"))
    S = (x - c).T @ (w[:, None] * (x - c))
    assert np.linalg.eigvalsh(S).min() > 0
    omega = np.array([0.2, 1.0, -0.5])
    energy = lambda z: np.sum(np.cross(omega, z) ** 2, axis=-1) / 2
    loss = w @ energy(x) - w.sum() * energy(c)
    assert loss == pytest.approx(omega @ (np.trace(S) * np.eye(3) - S) @ omega / 2, rel=1e-12)


def test_strict_membership_after_rounding():
    # All nodes are valid and their real mean is just inside. Stored f32
    # would put the centroid on an excluded plane.
    p = np.array([[0.75, 0, 0], [1.25, 0, 0]])
    w = np.array([1, 1 + 2.0**-25])
    a = represent(p, w, lambda x: x[:, 0] != 1)
    np.testing.assert_array_equal(a.rows, [0, 1])
    with pytest.raises(ValueError, match="after storage"):
        represent([[1 + 2.0**-26, 0, 0]], [1], lambda x: x[:, 0] > 1)
    with pytest.raises(ValueError, match="at input"):
        represent(p, w, lambda x: x[:, 0] > 1)
    with pytest.raises(ValueError, match="positive"):
        represent(p, [1, 0], lambda x: x[:, 0] > 0)


def test_multiple_material_patches_and_rank_deficiency():
    p = np.repeat([[-2.0, 1.0, 0.0], [2.0, 1.0, 0.0]], 9, axis=0)
    a = represent(p, np.ones(18), lambda x: abs(x[:, 0]) > 1)
    assert 2 <= len(a.rows) <= 4 and np.all(a.weights > 0)
    np.testing.assert_allclose(a.weights @ a.positions, p.sum(0), atol=1e-12)
    assert a.weights.sum() == pytest.approx(18)


def test_box_two_point_quadrature_and_overcompression():
    block = ti.geometry.SurfaceData.box([1.5, 0.5, 2])
    moment = run_path(str(Path(ti.__file__).parent / "examples/features/surface_moments.py"))
    ref = moment["integrate"](block.topology, block.positions)
    _, cov = ref.central()
    for n in (2, 6):
        nodes, weights = np.polynomial.legendre.leggauss(n)
        xyz = np.indices([n] * 3).reshape(3, -1).T
        p = nodes[xyz] * [1.5, 0.5, 2]
        w = np.prod(weights[xyz], axis=1) * 1.5
        np.testing.assert_allclose(p.T @ (w[:, None] * p) / ref.volume, cov, atol=1e-14)
        result = []
        for sign in np.ndindex(2, 2, 2):
            group = np.all((p > 0) == sign, axis=1)
            point = represent(p[group], w[group], lambda x: (abs(x) < [1.5, 0.5, 2]).all(1))
            assert point.rows is None
            assert point.weights[0] == pytest.approx(ref.volume / 8)
            result.append(point.positions[0])
        points = np.array(result, dtype=float)
        measured = points.T @ points / 8
        if n == 2:
            np.testing.assert_allclose(measured, cov, rtol=1e-7, atol=1e-14)
        else:
            assert np.all(np.diag(measured) < 0.85 * np.diag(cov))
