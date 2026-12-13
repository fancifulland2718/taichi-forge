from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti

example = run_path(str(Path(ti.__file__).parent / "examples/features/surface_moments.py"))
inertia, integrate = example["inertia"], example["integrate"]

D = ti.geometry.SurfaceData
Topology = ti.geometry.SurfaceTopology


def test_reference_simplex():
    p = np.vstack([np.zeros(3), np.eye(3), [1e12] * 3])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    m = integrate(Topology(len(p), t), p)
    assert m.volume == 1 / 6
    assert m.area == pytest.approx((3 + np.sqrt(3)) / 2)
    # Direct monomial integrals on the standard simplex, translated to zero.
    raw = m.first + m.volume * m.origin
    np.testing.assert_allclose(raw, np.ones(3) / 24)
    raw2 = m.second + np.outer(m.origin, m.first) + np.outer(raw, m.origin)
    np.testing.assert_allclose(raw2, (1 + np.eye(3)) / 120)
    c, cov = m.central()
    np.testing.assert_allclose(c, np.full(3, 0.25))
    np.testing.assert_allclose(cov, (4 * np.eye(3) - 1) / 80)


def test_signed_thin_shell():
    d = D.box([1, 1, 1])
    r = np.nextafter(np.float32(1), np.float32(0))
    p = np.vstack((d.positions, r * d.positions))
    t = np.vstack((d.triangles, 8 + d.triangles[:, ::-1]))
    x = float(r)
    v = 8 * (1 - x) * (1 + x + x * x)
    j = (2 / 3) * sum(x**k for k in range(5)) / (1 + x + x * x)
    for order in [np.arange(24), np.arange(24).reshape(2, -1).T.ravel(), np.random.default_rng(171).permutation(24)]:
        for sign in (1, -1):
            m = integrate(Topology(len(p), t[order, ::sign]), p)
            assert m.area == pytest.approx(24 * (1 + x * x), rel=1e-14)
            assert m.volume == pytest.approx(sign * v, rel=2e-8)
            center, cov = m.central()
            np.testing.assert_allclose(center, 0, atol=2e-8)
            np.testing.assert_allclose(inertia(cov), np.eye(3) * j, rtol=2e-8, atol=2e-9)


def test_signed_merge_through_zero_and_affine_instance():
    # A separate island and an equal-sized cavity cancel in the prefix.
    # The larger positive shell surrounds just the cavity.
    d = D.box([1, 1, 1])
    p = d.positions.astype(float)
    island = np.array([6.0, 2.0, -1.0])
    void = np.array([0.25, -0.375, 0.125])
    vertices = np.vstack([p + island, p + void, 2 * p])
    t = np.vstack([d.triangles, 8 + d.triangles[:, ::-1], 16 + d.triangles])
    top = Topology(len(vertices), t)
    c = (island - void) / 8
    cov = 4 / 3 * np.eye(3) + (np.outer(island, island) - np.outer(void, void)) / 8 - np.outer(c, c)
    shift = np.array([2**18, 2**16, -128])
    omega = np.array([1.0, -0.25, 3.0])
    for A in [np.eye(3), np.array([[0, -1.0, 0.25], [2.0, 0.0, 0.0], [0.0, 0.0, -0.5]])]:
        m = integrate(top, (vertices @ A.T + shift).astype(np.float32))
        center, C = m.central()
        assert m.volume == pytest.approx(np.linalg.det(A) * 64, rel=2e-12)
        np.testing.assert_allclose(center, A @ c + shift, rtol=0, atol=2e-12)
        H = A @ cov @ A.T
        J = np.eye(3) * np.trace(H) - H
        np.testing.assert_allclose(inertia(C), J, atol=2e-12, rtol=2e-12)
        assert omega @ inertia(C) @ omega / 2 == pytest.approx(omega @ J @ omega / 2, rel=2e-12)


def test_chart_rows_and_coincident_layers():
    for data in [D.box([1, 2, 3]), D.cylinder(1, 2, segments=13), D.sphere(1, segments=12, rings=6)]:
        rows = data.render.rows
        indices = data.render.indices.reshape(-1, 3)
        assert len(rows) > len(data.positions)
        with pytest.raises(ValueError, match="manifold"):
            integrate(Topology(len(rows), indices), data.positions[rows[:, 0]])
        logical = rows[indices, 0]
        np.testing.assert_array_equal(logical, data.triangles)
        m = integrate(data.topology, data.positions)
        n = integrate(Topology(len(data.positions), logical[::-1]), data.positions)
        for attr in ("area", "volume", "origin", "first", "second"):
            np.testing.assert_array_equal(getattr(m, attr), getattr(n, attr))
    d = D.box([1, 2, 3])
    p = np.tile(d.positions, (2, 1))
    t = np.vstack((d.triangles, d.triangles[:, ::-1] + 8))
    top = Topology(len(p), t)
    assert top.diagnostics.self_intersection == "unchecked"
    assert len(top.diagnostics.components) == 2
    m = integrate(top, p)
    assert m.area == 176 and m.volume == 0
    with pytest.raises(ValueError, match="zero signed volume"):
        m.central()
    # Same connectivity can also describe intersecting shells. The algebraic
    # integral is defined here, even though it does not measure a union.
    p[8:, 0] += 1
    t[12:] = d.triangles + 8
    assert integrate(Topology(len(p), t), p).volume == 96


def test_invalid_connectivity_and_nonfinite_geometry():
    d = D.box([1, 2, 3])
    t = d.triangles
    for faces in [t[1:], np.vstack((t, t[0])), np.vstack((t[1:], t[0, ::-1])), np.vstack((t, [0, 1, 6]))]:
        with pytest.raises(ValueError, match="manifold"):
            integrate(Topology(8, faces), d.positions)
    for x in (d.positions[1], np.inf):
        p = d.positions.copy()
        p[0] = x
        with pytest.raises(ValueError):
            integrate(d.topology, p)


def test_uniform_scale_and_sphere_refinement():
    last = np.full(3, np.inf)
    for n in (8, 16, 32, 64):
        sphere = D.sphere(1, segments=n, rings=n // 2)
        m = integrate(sphere.topology, sphere.positions)
        center, C = m.central()
        np.testing.assert_allclose(center, 0, atol=1e-12)
        errors = np.abs(
            [m.area / (4 * np.pi) - 1, m.volume / (4 * np.pi / 3) - 1, np.linalg.norm(inertia(C) - 0.4 * np.eye(3))]
        )
        assert (errors < last * 0.32).all()
        last = errors
        for factor in (2.0**-6, 2.0**8):
            n2 = integrate(sphere.topology, factor * sphere.positions)
            for name, power in [("area", 2), ("volume", 3), ("first", 4), ("second", 5)]:
                np.testing.assert_allclose(getattr(n2, name), getattr(m, name) * factor**power, rtol=2e-12)


def test_axial_inertia_of_tilted_bar():
    # Orthogonal integer columns of length 3 keep all stored endpoints exact.
    d = D.box([1, 1, 1])
    R = np.array([[1, 2, -2], [2, 1, 2], [2, -2, -1]], float)
    h = 2.0**-13
    a = R * [1, h, h / 2]
    p = (d.positions @ a.T).astype(np.float32)
    m = integrate(d.topology, p)
    _, C = m.central()
    j = inertia(C)
    axial = 3 * (h**2 + (h / 2) ** 2)
    np.testing.assert_allclose(C, a @ a.T / 3, atol=2e-12, rtol=2e-12)
    assert np.linalg.eigvalsh(j)[0] == pytest.approx(axial, rel=1e-5, abs=0)
    omega = R[:, 0]
    assert omega @ j @ omega / 2 == pytest.approx(4.5 * axial, rel=1e-5, abs=0)
