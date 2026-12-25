from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


example = run_path(str(Path(ti.__file__).parent / "examples/features/deforming_shell_moments.py"))
ShellMoments = example["ShellMoments"]


@test_utils.test(arch=ARCHS)
def test_deform_one_shell_and_restore():
    top, points = example["two_boxes"]()
    x = ti.Vector.field(3, ti.f32, shape=len(points))
    rest = ti.Vector.field(3, ti.f32, shape=len(points))
    x.from_numpy(points)
    rest.from_numpy(points)
    with pytest.raises(ValueError, match="closed"):
        ShellMoments(ti.geometry.SurfaceTopology(len(points), top.triangles[1:]), x)
    shells = ShellMoments(top, x)

    point = ti.math.vec3(2, -3, 4)
    out = ti.Matrix.field(4, 4, ti.f32, shape=2)
    initial = None
    for t in (0.0, 0.5, 1.0, 0.0):
        example["deform"](x, rest, t)
        shells.update()
        example["moments_about"](shells.raw, point, out)
        shifted = out.to_numpy()
        r = shells.raw.to_numpy()
        assert r["finite"].all() and r["faces_ok"].all()
        np.testing.assert_allclose(r["volume"], [48, -48 * (1 + t / 2)], rtol=2e-6)
        for i, m in enumerate(shells.reference()):
            np.testing.assert_array_equal(r["origin"][i], m.origin)
            np.testing.assert_allclose(r["first"][i], m.first, rtol=2e-6)
            np.testing.assert_allclose(r["second"][i], m.second, rtol=2e-6)
            first, second = m.about([2, -3, 4])
            np.testing.assert_allclose(shifted[i, :3, :3], second, rtol=2e-6, atol=5e-5)
            np.testing.assert_allclose(shifted[i, :3, 3], first, rtol=2e-6)
            np.testing.assert_array_equal(shifted[i, 3], shifted[i, :, 3])
            assert shifted[i, 3, 3] == r["volume"][i]
        if initial is None:
            initial = r
        for key in r:
            np.testing.assert_array_equal(r[key][0], initial[key][0])
            if t == 0:
                np.testing.assert_array_equal(r[key][1], initial[key][1])

    # Current geometry can fail even with unchanged, admissible connectivity.
    collapsed = points.copy()
    collapsed[9] = collapsed[8]
    x.from_numpy(collapsed)
    shells.update()
    np.testing.assert_array_equal(shells.raw.faces_ok.to_numpy(), [1, 0])
    example["moments_about"](shells.raw, point, out)
    invalid = out.to_numpy()
    assert np.isfinite(invalid[0]).all() and np.isnan(invalid[1]).all()
    assert shells.reference()[1] is None

    for value in (np.nan, np.inf):
        bad = points.copy()
        bad[11, 2] = value
        x.from_numpy(bad)
        shells.update()
        np.testing.assert_array_equal(shells.raw.finite.to_numpy(), [1, 0])
        with pytest.raises(ValueError, match="finite"):
            shells.reference()

    # Every Q_zz contribution fits, but their sum -576 * 2**120 overflows.
    large = points.copy()
    large[8:] *= 2.0**24
    x.from_numpy(large)
    shells.update()
    np.testing.assert_array_equal(shells.raw.finite.to_numpy(), [1, 0])
    x.from_numpy(points)
    shells.update()
    for key, data in shells.raw.to_numpy().items():
        np.testing.assert_array_equal(data, initial[key])


@test_utils.test(arch=ARCHS)
def test_finite_flat_shell_and_small_volume():
    top = ti.geometry.SurfaceTopology(4, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    x = ti.Vector.field(3, ti.f32, shape=4)
    shells = ShellMoments(top, x)
    u, v = np.array([[348809, 737849, -585193], [807179, 698544, 557231]], np.float32) / 2.0**20
    points = np.array([[0, 0, 0], u, v, u + v], np.float32)
    x.from_numpy(points)
    shells.update()
    r = shells.raw.to_numpy()
    assert r["finite"][0] and r["faces_ok"][0]
    assert abs(r["volume"][0]) < 1e-7  # A nonzero residual cannot determine orientation.
    (flat,) = shells.reference()
    assert flat.volume == 0 and flat.centroid is None

    # The same f32 residual can persist one ULP away from the plane.
    points[3, 2] = np.nextafter(points[3, 2], np.float32(np.inf))
    x.from_numpy(points)
    shells.update()
    (near,) = shells.reference()
    assert near.volume < 0 and near.centroid is not None
    assert abs(shells.raw.volume[0] - near.volume) < 1e-7

    # A fused multiply-add can leave a small cross product on this line.
    x.from_numpy(np.array([[0, 0, 0], u, 3 * u, v], np.float32))
    shells.update()
    assert shells.raw.finite[0] and not shells.raw.faces_ok[0]
    assert shells.reference() == (None,)

    h = 2.0**-30
    x.from_numpy(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, h]], np.float32))
    shells.update()
    assert shells.raw.finite[0] and shells.raw.faces_ok[0]
    (thin,) = shells.reference()
    assert thin.volume == h / 6 and thin.centroid is not None
    np.testing.assert_allclose(shells.raw.volume.to_numpy(), [thin.volume], rtol=2e-6, atol=0)
