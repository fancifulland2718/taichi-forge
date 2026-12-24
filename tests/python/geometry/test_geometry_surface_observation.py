import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._differential.surface_observation import NormalObservation

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS
from tests.python.geometry.test_geometry_hinge import fold


def vec(x):
    v = ti.Vector.field(3, ti.f32, shape=len(x))
    v.from_numpy(np.asarray(x, "f"))
    return v


@test_utils.test(arch=ARCHS, fast_math=False)
def test_observation_adjoint():
    p = fold(0.72)
    p[2, 0] = 0.25
    t = np.array([[0, 1, 2], [1, 0, 3]])
    mesh = ti.Mesh(p, t)
    dx = np.random.default_rng(372).normal(size=p.shape).astype("f")
    out = vec(np.zeros_like(p))
    x, d = mesh.positions, vec(dx)
    for split in (False, True):
        slots = np.arange(6).reshape(-1, 3) if split else t
        weights = np.array([[0.4, 0.6, 0.9], [0.2, 0.7, 0.4]], "f")
        obs = NormalObservation(mesh.faces, slots, weights)
        seed = np.zeros((obs.count, 3), "f")
        seed[0] = [0.1, 0.7, -0.3]
        s = vec(seed)
        with pytest.raises(ValueError, match="forward"):
            obs.transpose(s, out)

        def observe(y):
            a, b, c = y[t].transpose(1, 0, 2)
            raw = np.cross(b - a, c - a)
            z = np.zeros_like(seed, dtype=float)
            np.add.at(z, slots, weights[:, :, None] * raw[:, None])
            return z / np.linalg.norm(z, axis=1, keepdims=True)

        x.from_numpy(p)
        obs.forward(x, d)
        np.testing.assert_allclose(obs.normal.to_numpy(), observe(p.astype(float)), atol=3e-7)
        h = 1e-5
        diff = (observe(p + h * dx.astype(float)) - observe(p - h * dx.astype(float))) / (2 * h)
        np.testing.assert_allclose(obs.tangent.to_numpy(), diff, atol=1.0e-6, rtol=2.0e-6)
        x.fill(0.0)
        out.fill(0.0)
        obs.transpose(s, out)
        grad = out.to_numpy()
        assert (grad * dx).sum() == pytest.approx((diff * seed).sum(), abs=1.0e-6)
        for j in range(4):
            for k in range(3):
                shift = np.zeros((4, 3))
                shift[j, k] = h
                ref = ((observe(p + shift) - observe(p - shift)) * seed).sum() / (2 * h)
                assert grad[j, k] == pytest.approx(ref, abs=3.0e-7)
        assert bool(np.linalg.norm(grad[3]) > 0) == (not split)
        np.testing.assert_allclose(grad.sum(0), 0.0, atol=2.0e-7)
    with pytest.raises(ValueError):
        NormalObservation(mesh.faces, np.zeros((2, 3), "i"))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_cancelled_smoothing_group():
    mesh = ti.Mesh(fold(np.pi - 1.0e-7), np.array([[0, 1, 2], [1, 0, 3]]))
    obs = NormalObservation(mesh.faces)
    seed = vec(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]))
    out = vec(np.zeros((4, 3)))
    obs.forward(mesh.positions, seed)
    np.testing.assert_array_equal(obs.invalid.to_numpy(), [1, 1, 0, 0])
    obs.transpose(seed, out)
    np.testing.assert_array_equal(out.to_numpy(), 0.0)
