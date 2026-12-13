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
