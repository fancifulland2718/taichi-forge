"""Small matrix regressions compare invariants, independent of eigenvector signs."""

from itertools import permutations

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


_ARCH = dict(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
_DTYPES = [(ti.f32, np.float32), (ti.f64, np.float64)]


@pytest.mark.parametrize("dt,host", _DTYPES)
@test_utils.test(**_ARCH)
def test_symmetric_three_basis_and_spectrum(dt, host):
    @ti.kernel
    def solve(a: ti.types.ndarray(dt, 3), out: ti.types.ndarray(dt, 2)):
        for i in range(a.shape[0]):
            matrix = ti.Matrix([[a[i, j, k] for k in ti.static(range(3))] for j in ti.static(range(3))])
            w, q = ti.sym_eig(matrix, dt)
            for j in ti.static(range(3)):
                out[i, j] = w[j]
                for k in ti.static(range(3)):
                    out[i, 3 + j * 3 + k] = q[j, k]

    cases = [np.zeros((3, 3)), np.eye(3), np.ones((3, 3))]
    for axes in [(1, 2, 3), (-1, 0, 1), (-6, 2, 9), (1, 1, 3)]:
        cases.extend(np.diag(p) for p in permutations(axes))
    rng = np.random.default_rng(7203)
    eps = np.finfo(host).eps
    for scale in (1e-24, 1.0, 1e24):
        for spectrum in ((1, 1 + 16 * eps, 4), (0, 0, 1), (-2, 1e-9, 7), (1, 1, 1)):
            for _ in range(12):
                basis, _ = np.linalg.qr(rng.standard_normal((3, 3)))
                a = (basis * spectrum) @ basis.T
                cases.append((a + a.T) * (0.5 * scale))
    inputs = np.asarray(cases, dtype=host)
    out = np.empty((len(inputs), 12), host)
    solve(inputs, out)
    assert np.isfinite(out).all()
    eigenvalues = out[:, :3].astype(np.float64)
    q = out[:, 3:].reshape(-1, 3, 3).astype(np.float64)
    matrix = inputs.astype(np.float64)
    scale = np.abs(matrix).max(axis=(1, 2))
    scale[scale == 0] = 1
    assert np.all(np.diff(eigenvalues, axis=1) >= 0)
    assert np.max(np.abs(eigenvalues - np.linalg.eigvalsh(matrix)) / scale[:, None]) < 32 * eps
    assert np.max(np.abs(matrix @ q - q * eigenvalues[:, None, :]) / scale[:, None, None]) < 32 * eps
    assert np.max(np.abs(q.transpose(0, 2, 1) @ q - np.eye(3))) < 32 * eps


@pytest.mark.parametrize("dt,host", _DTYPES)
@test_utils.test(**_ARCH)
def test_two_by_two_eig_preserves_small_real_root(dt, host):
    @ti.kernel
    def solve(a: dt, b: dt, c: dt, d: dt) -> ti.types.vector(2, dt):
        values, vectors = ti.eig(ti.Matrix([[a, b], [c, d]]), dt)
        return ti.Vector([values[0, 0], values[1, 0]])

    n = 26 if dt == ti.f32 else 55
    for sign in (-1, 1):
        for exponent in (n - 2, n, n + 6, n * 2):
            tiny = sign * 2.0**-exponent
            for a, d in ((1, tiny), (tiny, 1), (-1, tiny), (tiny, -1)):
                for b, c in ((0, 0), (0.25, 0), (0, -0.25)):
                    np.testing.assert_array_equal(solve(a, b, c, d).to_numpy(), [max(a, d), min(a, d)])
            # Near-singular pair with no structural zero.
            small = tiny / 2
            pair = solve(1, .5, tiny, tiny).to_numpy()
            np.testing.assert_allclose(pair[1], small / pair[0], rtol=4*np.finfo(host).eps, atol=0)


@pytest.mark.parametrize("dt,host", _DTYPES)
@test_utils.test(**_ARCH)
def test_two_by_two_real_and_complex_eigenspaces(dt, host):
    @ti.kernel
    def solve(a: ti.types.ndarray(dt, 3), n: ti.i32, out: ti.types.ndarray(dt, 2)):
        for i in range(a.shape[0]):
            m = ti.Matrix([[a[i, 0, 0], a[i, 0, 1]], [a[i, 1, 0], a[i, 1, 1]]])
            values, vectors = ti.eig(m, dt)
            for j in ti.static(range(2)):
                for k in ti.static(range(2)):
                    out[i, 2 * j + k] = values[j, k]
                for k in ti.static(range(4)):
                    out[i, 4 + 4 * j + k] = vectors[k, j]
            if i < n:
                w, q = ti.sym_eig(m, dt)
                for j in ti.static(range(2)):
                    out[i, 12 + j] = w[j]
                    for k in ti.static(range(2)):
                        out[i, 14 + j * 2 + k] = q[k, j]

    delta = 2.0 ** (-13 if host == np.float32 else -29)
    symmetric = [[[1, d], [d, 1]] for d in (delta, delta * 4, -delta / 4, 0)]
    symmetric += [np.diag(pair) for pair in [(1, 2), (2, 1), (0, 3), (-3, -1), (0, 0)]]
    symmetric += [np.array([[2, -1], [-1, 2]]) * scale for scale in (1e-24, 1e24)]
    other = [[[1, 1], [0, 1]], [[1, 0], [1, 1]], [[2, -3], [4, 1]], [[2, 7], [0, -1]]]
    k = 90 if host == np.float32 else 600
    other += [[[0, 2.0**k], [sign * 2.0**-k, 0]] for sign in (1, -1)]
    n = len(symmetric)
    a = np.array(symmetric + other, host)
    out = np.zeros((len(a), 18), host)
    solve(a, n, out)
    assert np.isfinite(out).all()
    data = out.astype(np.float64)
    w = data[:, 0:4:2] + 1j * data[:, 1:4:2]
    np.testing.assert_allclose(w[-2:], [[1, -1], [1j, -1j]], rtol=4 * np.finfo(host).eps)
    q = (data[:, 4:12:2] + 1j * data[:, 5:12:2]).reshape(-1, 2, 2).transpose(0, 2, 1)
    tol = 16 * np.finfo(host).eps
    for matrix, vals, vecs in [(a, w, q), (a[:n], data[:n, 12:14], data[:n, 14:].reshape(-1, 2, 2).transpose(0, 2, 1))]:
        scale = np.max(np.abs(matrix), axis=(1, 2))
        scale[scale == 0] = 1
        assert np.max(np.abs(matrix @ vecs - vecs * vals[:, None, :]) / scale[:, None, None]) < tol
        assert np.max(np.abs(np.linalg.norm(vecs, axis=1) - 1)) < tol
        assert np.max(np.abs(vecs[:n].conj().transpose(0, 2, 1) @ vecs[:n] - np.eye(2))) < tol
    np.testing.assert_array_equal(out[:4, 12:14], [[1 + abs(m[0][1]), 1 - abs(m[0][1])] for m in symmetric[:4]])


@pytest.mark.parametrize("dt,host", _DTYPES)
@test_utils.test(**_ARCH)
def test_two_by_two_svd_scale_and_rank(dt, host):
    @ti.kernel
    def solve(a: ti.types.ndarray(dt, 3), out: ti.types.ndarray(dt, 3)):
        for i in range(a.shape[0]):
            m = ti.Matrix([[a[i, 0, 0], a[i, 0, 1]], [a[i, 1, 0], a[i, 1, 1]]])
            u, s, v = ti.svd(m, dt)
            for j in ti.static(range(2)):
                out[i, 4, j] = s[j, j]
                for k in ti.static(range(2)):
                    out[i, j, k] = u[j, k]
                    out[i, j + 2, k] = v[j, k]

    inputs = [np.array([[2, 1], [1, 2]]) * x for x in (1e-24, 1e-8, 1e-6, 9e-6, 1.1e-5, 1, 1e24)]
    a = np.array(inputs + [np.zeros((2, 2)), [[0, 0], [0, -2]], [[1, 2], [2, 4]], [[0.25, 3], [4, 1]]], host)
    out = np.empty((len(a), 5, 2), host)
    solve(a, out)
    assert np.isfinite(out).all()
    data = out.astype(np.float64)
    u, s, v = data[:, :2], data[:, 4], data[:, 2:4]
    scale = np.max(np.abs(a), axis=(1, 2))
    scale[scale == 0] = 1
    tol = 16 * np.finfo(host).eps
    assert (s[:, 0] >= s[:, 1]).all() and (s[:, 1] >= 0).all()
    assert np.max(np.abs(s - np.linalg.svd(a.astype(np.float64), compute_uv=False)) / scale[:, None]) < tol
    for q in (u, v):
        assert np.max(np.abs(q.transpose(0, 2, 1) @ q - np.eye(2))) < tol
    reconstructed = (u * s[:, None, :]) @ v.transpose(0, 2, 1)
    assert np.max(np.abs(reconstructed - a) / scale[:, None, None]) < tol


@pytest.mark.parametrize("dt,host", _DTYPES)
@test_utils.test(**_ARCH)
def test_three_by_three_svd_and_polar_scale(dt, host):
    @ti.kernel
    def decompose(a: ti.types.ndarray(dt, 3), out: ti.types.ndarray(dt, 4)):
        for i in range(a.shape[0]):
            m = ti.Matrix([[a[i, j, k] for k in ti.static(range(3))] for j in ti.static(range(3))])
            u, s, v = ti.svd(m, dt)
            r, p = ti.polar_decompose(m, dt)
            for j, k in ti.static(ti.ndrange(3, 3)):
                out[i, 0, j, k] = u[j, k]
                out[i, 1, j, k] = s[j, k]
                out[i, 2, j, k] = v[j, k]
                out[i, 3, j, k] = r[j, k]
                out[i, 4, j, k] = p[j, k]

    rotation = np.roll(np.eye(3), 1, axis=1)
    limit = 80 if host == np.float32 else 600
    scales = np.exp2([-limit, -20, 0, limit])
    bases = [rotation, np.diag([1, 2, -3]), np.array([[1, 0, .5], [.25, 1, 0], [0, .25, 1]])]
    a = np.array([base * s for base in bases for s in scales] + [np.zeros((3, 3))], host)
    out = np.empty((len(a), 5, 3, 3), dtype=host)
    decompose(a, out)
    assert np.isfinite(out).all()
    u, s, v, r, p = out.astype(np.float64).swapaxes(0, 1)
    scale = np.abs(a).max(axis=(1, 2)).astype(np.float64)
    scale[scale == 0] = 1
    ref = a / scale[:, None, None]
    s, p = s / scale[:, None, None], p / scale[:, None, None]
    # 3D signed SVD keeps rotations proper and may encode reflection in S.
    tol = 2e-5 if host == np.float32 else 1e-6
    for q in (u, v, r):
        assert np.max(np.abs(q.transpose(0, 2, 1) @ q - np.eye(3))) < tol
    assert np.max(np.abs(u @ s @ v.transpose(0, 2, 1) - ref)) < tol
    assert np.max(np.abs(r @ p - ref)) < tol
    assert np.max(np.abs(r[:len(scales)] - rotation)) < tol
    singular = np.sort(np.abs(np.diagonal(s, axis1=1, axis2=2)), axis=1)[:, ::-1]
    np.testing.assert_allclose(singular, np.linalg.svd(ref, compute_uv=False), atol=tol)
