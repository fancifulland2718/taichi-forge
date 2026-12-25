import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._differential.tet4 import signed_tet_moments, volume_moments

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


TET = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
UNIT = np.vstack([np.zeros(3), np.eye(3)])


def box(other_diagonal=False):
    x = np.array([[0, 0], [2, 0], [2, 4], [0, 4]] * 2)
    x = np.column_stack((x, np.repeat([0, 6], 4)))
    quads = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    if other_diagonal:
        quads = np.roll(quads, 1, axis=1)
    return x, quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)


def test_simplex_change_of_origin():
    shift = np.array([2, -3, 4])
    top = ti.geometry.SurfaceTopology(4, TET)
    p = UNIT + shift
    (m,) = volume_moments(top, p)
    assert m.volume == 1 / 6
    np.testing.assert_array_equal(m.origin, shift)
    np.testing.assert_array_equal(m.centroid, shift + 0.25)
    np.testing.assert_allclose(m.first, np.ones(3) / 24)
    np.testing.assert_allclose(m.second, (1 + np.eye(3)) / 120)
    first, second = m.about(np.zeros(3))
    np.testing.assert_allclose(first, (shift + 0.25) / 6)
    # Integral of (x + 2)(y - 3) includes both linear terms, even
    # though the first three incident tetrahedra have zero volume.
    assert second[0, 1] == pytest.approx(1 / 120 - 1 / 24 - 1)
    np.testing.assert_allclose(m.about(m.centroid)[1], m.central_second, atol=1e-15)
    with pytest.raises(ValueError, match="origin"):
        m.about([0, np.inf, 0])


def test_box_diagonals_winding_and_distant_components():
    shift = np.array([2**40, -(2**39), 2**38])
    q = np.array([[3, -4, 0], [4, 3, 0], [0, 0, 5]]) / 5
    for other in (False, True):
        x, t = box(other)
        p = np.vstack([x @ q.T, x + shift])
        top = ti.geometry.SurfaceTopology(16, np.vstack([t, 8 + t[:, ::-1]]))
        a, b = volume_moments(top, p)
        np.testing.assert_allclose([a.volume, b.volume], top.measure(p).signed_volumes)
        np.testing.assert_allclose(a.centroid, q @ [1, 2, 3])
        np.testing.assert_array_equal(b.centroid, shift + [1, 2, 3])
        central = 48 * np.diag([2, 4, 6]) ** 2 / 12
        np.testing.assert_allclose(a.central_second, q @ central @ q.T, atol=1e-13)
        np.testing.assert_array_equal(b.central_second, -central)
        (positive,) = volume_moments(ti.geometry.SurfaceTopology(8, t), x + shift)
        np.testing.assert_array_equal(b.centroid, positive.centroid)
        for key in ("volume", "first", "second", "central_second"):
            np.testing.assert_array_equal(getattr(b, key), -getattr(positive, key))


def test_component_admission_and_exact_plane():
    # All four faces have area. Individual terms of the determinant
    # need more than 53 bits even for these binary input coordinates.
    u, v = np.array([[348809, 737849, -585193], [807179, 698544, 557231]], float) / 2**20
    p = np.array([[0, 0, 0], u, v, u + v])
    flipped = TET.copy()
    flipped[0] = flipped[0, ::-1]
    faces = np.vstack([TET, TET[:3] + 4, flipped + 8, TET + 12, TET + 16])
    x = np.vstack([p, UNIT, UNIT, UNIT[[0, 1, 2, 0]], UNIT])
    top = ti.geometry.SurfaceTopology(len(x), faces)
    flat, opened, wrong, collapsed, good = volume_moments(top, x)
    assert opened is wrong is collapsed is None
    assert good.volume == 1 / 6
    assert flat.volume == 0 and flat.centroid is None and flat.central_second is None
    np.testing.assert_array_equal(flat.second, 0)
    x[3, 2] = np.nextafter(x[3, 2], np.inf)
    thin = volume_moments(top, x)[0]
    assert thin.volume < 0
    np.testing.assert_allclose(thin.centroid, x[:4].mean(axis=0))
    assert flat.volume == 0


def test_zero_total_retains_signed_integrals():
    # Two opposite cones over one base, with equal heights and offset
    # apices. The chain is closed but does not describe an embedded solid.
    p = np.vstack([UNIT, [1, 0, 1]])
    sides = TET[1:]
    other = np.where(sides == 3, 4, sides)
    top = ti.geometry.SurfaceTopology(5, np.vstack([sides, other[:, ::-1]]))
    (m,) = volume_moments(top, p)
    assert m.volume == 0 and m.centroid is None and m.central_second is None
    np.testing.assert_allclose(m.first, [-1 / 24, 0, 0])
    assert m.second[0, 2] == pytest.approx(-1 / 60)
    assert top.diagnostics.self_intersection == "unchecked"


def test_moment_range():
    top = ti.geometry.SurfaceTopology(4, TET)
    for power in (-230, 220):
        with pytest.raises(ValueError, match="rescale"):
            volume_moments(top, UNIT * 2.0**power)


@test_utils.test(arch=ARCHS)
def test_local_contributions_reduce_to_shell():
    _check_local_contributions()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_local_contributions_without_fast_math():
    _check_local_contributions()


def _check_local_contributions():
    @ti.kernel
    def evaluate(p: ti.types.ndarray(ti.math.vec3, 2), out: ti.types.ndarray(ti.f32, 2)):
        for i in range(p.shape[0]):
            t = signed_tet_moments(p[i, 0], p[i, 1], p[i, 2], p[i, 3])
            out[i, 0] = ti.cast(t.valid, ti.f32)
            out[i, 1] = t.volume
            for j in ti.static(range(3)):
                out[i, 2 + j] = t.first[j]
                for k in ti.static(range(3)):
                    out[i, 5 + 3 * j + k] = t.second[j, k]

    x, faces = box()
    # An exterior apex forces cancellation of positive and negative terms.
    apex = np.array([3, -1, 2])
    cells = np.empty((len(faces), 4, 3), "f")
    cells[:, 0], cells[:, 1:] = apex, x[faces]
    out = np.empty((len(cells), 14), "f")
    evaluate(cells, out)
    assert np.all(out[:, 0] == 1)
    assert out[:, 1].min() < 0 < out[:, 1].max()
    total = out.astype(float).sum(axis=0)
    (m,) = volume_moments(ti.geometry.SurfaceTopology(len(x), faces), x)
    first, second = m.about(apex)
    np.testing.assert_allclose(total[1], m.volume, rtol=2e-6)
    np.testing.assert_allclose(total[2:5], first, rtol=2e-6)
    np.testing.assert_allclose(total[5:].reshape(3, 3), second, rtol=2e-6)

    # A near-zero component needs an absolute tolerance in local units.
    # Compare the same quantized inputs on each backend, including flat tets.
    rng = np.random.default_rng(206)
    p = rng.uniform(-1, 1, (480, 4, 3)).astype("f")
    p[:96] = rng.integers(-1800, 1800, (96, 4, 3)) / 2048
    p[:96, 3] = p[:96, 1] + p[:96, 2] - p[:96, 0]
    p[48:96, 3, 2] = np.nextafter(p[48:96, 3, 2], np.float32(np.inf))
    p *= np.exp2(np.arange(len(p)) % 9 - 4)[:, None, None]
    out = np.empty((len(p), 14), "f")
    evaluate(p, out)
    assert np.all(out[:, 0] == 1)
    r = p[:, 1:].astype(float) - p[:, :1].astype(float)
    volume = np.linalg.det(r) / 6
    first = volume[:, None] * r.sum(axis=1) / 4
    second = volume[:, None, None] * (r.transpose(0, 2, 1) @ ((1 + np.eye(3)) / 20) @ r)
    length = np.abs(r).max(axis=(1, 2))
    expected = np.column_stack((volume, first, second.reshape(-1, 9)))
    units = length[:, None] ** np.array([3] + [4] * 3 + [5] * 9)
    np.testing.assert_allclose((out[:, 1:] - expected) / units, 0, atol=2e-6)

    p[0] = UNIT * 2.0**28  # V and first fit in f32, second does not.
    evaluate(p, out)
    assert out[0, 0] == 0
