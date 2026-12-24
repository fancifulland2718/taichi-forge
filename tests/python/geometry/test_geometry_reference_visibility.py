from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti

ref = run_path(str(Path(ti.__file__).parent / "examples/features/reference_visibility.py"))
visibility = ref["visibility"]
CLEAR, TOUCH, BLOCKED = (ref[name] for name in ("CLEAR", "TOUCH", "BLOCKED"))


def test_only_the_source_point_is_excluded():
    cube = ti.geometry.SurfaceData.box([1, 2, 3])
    x = cube.positions
    samples = np.array([[0.0, 0, 0], x[0], x[1], [-1, 0, 0], [-1, -2, -4], [-1, -2, 0], [0, 1, 6]], "f")
    for faces in [cube.triangles, cube.triangles[::-1, ::-1]]:
        got = visibility(x, faces, 0, samples)
        # The outward extension beyond the source has no further intersection.
        # This query cannot establish membership of an unknown endpoint.
        assert got.tolist() == [CLEAR, TOUCH, TOUCH, TOUCH, CLEAR, TOUCH, BLOCKED]
    with pytest.raises(ValueError):
        visibility(x, cube.triangles, 0, samples.astype(float))


def test_small_gap_and_shared_diagonal():
    # Two separate boxes. The first positive hit can be arbitrarily close
    # to the starting vertex in segment parameter space.
    a = ti.geometry.SurfaceData.box([1, 1, 1])
    for gap in (2.0**-10, 2.0**-26):
        p = np.vstack([a.positions - [1, 0, 0], (a.positions + [1, 0, 0]) * [1.0, 2.0, 2.0] + [gap, 0, 0]]).astype("f")
        t = np.vstack([a.triangles, 8 + a.triangles])
        source = np.flatnonzero(np.all(p == [0, 1, 1], axis=1))[0]
        targets = np.array([[-1, 0, 0], [1, 0, 0], [1, 0.5, -0.125]], "f")
        result = visibility(p, t, source, targets)
        assert result[0] == CLEAR and result[1] == TOUCH and result[2] == BLOCKED


def test_coplanar_grazing_and_endpoint():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [-1, 1, 0], [0.25, 0.25, -1]], "f")
    t = np.array([[0, 1, 2]], int)
    targets = np.array([[2, 0, 0], [2, 1, 0], [2, 4, 0], [0, 0, 0], [-2, 0, 0]], "f")
    assert visibility(p, t, 3, targets).tolist() == [TOUCH, TOUCH, CLEAR, TOUCH, CLEAR]
    assert visibility(p, t, 4, np.array([[2, 1, 0]], "f"))[0] == TOUCH
    assert visibility(p, t, 5, np.array([[0.25, 0.25, 0], [0.25, 0.25, 1]], "f")).tolist() == [TOUCH, BLOCKED]


def test_visible_subset_of_connected_ring():
    d = ti.geometry.SurfaceData.washer(1, 2, 0.5, segments=16)
    assert len(d.topology.diagnostics.components) == 1
    i = np.argmin(np.linalg.norm(d.positions - [1, 0, 0.5], axis=1))
    x = np.array([[1.4, 0.12, 0], [-1.5, 0.1, 0], [1.3, 0.1, -0.2]], "f")
    out = visibility(d.positions, d.triangles, i, x)
    assert out[0] == out[2] == CLEAR and out[1] != CLEAR
    order = [2, 0, 1]
    np.testing.assert_array_equal(visibility(d.positions, d.triangles, i, x[order]), out[order])
