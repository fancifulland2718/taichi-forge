from fractions import Fraction as F

import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_display import display

from benchmarks.geometry_heightfield_display_reference import audit, diagonal
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_same_xy_and_retirement():
    h = np.array([[0, 0], [0, 1]], "f")
    f = Heightfield(h, (0, 1), (0, 1), base=0.125)
    d = display(f)
    np.testing.assert_array_equal(d.vertices[d.triangles], f.vertices[f.triangles])
    v = d.source(0, (0.0, 0.5, 0.5))
    assert v.cell == (0, 0) and v.uv == (0.5, 0.5)
    assert v.interpolated == (0.0, 0.5, 0.5, 0.0)
    assert v.weights == (0.25,) * 4
    assert v.height == 0.375 and d.error == 0.25
    assert display(f, tolerance=1 / 256).error == 1 / 256
    with pytest.raises(ValueError):
        d.source(-1, (0.0, 0.5, 0.5))
    f.replace(h, (0, 1), (0, 1))
    with pytest.raises(ValueError, match="stale"):
        d.source(0, (1.0, 0.0, 0.0))


@test_utils.test(arch=ARCHS, fast_math=False)
def test_union_of_knots_and_actual_edge_extrema():
    f = Heightfield(
        np.array([[0.15, 0.6, 0.03], [0.3, -0.9, 0.03], [0.7, 0.8, 0]], "f"),
        (-1.17, 1.3),
        (-0.6, 0.9),
        base=0.7,
    )
    for flip in (True, False):
        mesh = display(f, divisions=np.array([[1, 5], [3, 2]]), flip=flip)
        assert mesh.transitions == 4 + 2 + 5 + 3
        assert mesh.nbytes == sum(
            a.nbytes
            for a in (
                mesh.divisions,
                mesh.vertices,
                mesh.triangles,
                mesh.cells,
                mesh.normals,
            )
        )
        assert audit(mesh) > 0
        for k in range(len(mesh.triangles)):
            bary = np.array([0.25, 0.25, 0.5])
            mapping = mesh.source(k, bary)
            cell = f.heights
            j, i = mapping.cell
            z = np.dot(mapping.weights, cell[j : j + 2, i : i + 2].ravel())
            assert abs(z - bary @ mesh.vertices[mesh.triangles[k], 2]) <= mesh.error
    with pytest.raises(ValueError, match="budget"):
        display(f, divisions=100000, max_faces=1000000)
    with pytest.raises(ValueError, match="budget"):
        display(f, max_bytes=1)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_rounding_and_local_savings():
    f = Heightfield(np.array([[1, 1], [1, 1 + 2**-23]], "f"), (0, 1), (0, 1))
    # Ideal n=2 satisfies this bound. Stored midpoint heights do not.
    with pytest.raises(ValueError, match="stored mesh"):
        display(f, tolerance=2**-27)
    assert audit(display(f, divisions=2)) > F(1, 2**27)
    h = np.zeros((4, 5), "f")
    h[0, 0] = 0.03
    f = f.replace(h, (0, 1), (0, 1))
    d = display(f, tolerance=0.001, local=True)
    assert len(d.triangles) < len(display(f, tolerance=0.001).triangles)
    assert audit(d) <= F(0.001)
    g = f.replace(np.zeros((2, 2), "f"), (1, 1 + 2**-23), (0, 1))
    with pytest.raises(ValueError, match="collapsed"):
        display(g, divisions=2)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_bounded_height_does_not_preserve_tangency():
    f = Heightfield(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
    rows = np.array([[0, 1, z, 1, -1, 0, 0, 1] for z in (-(2**-20), 0, 2**-20)], "f")
    first, touch, miss = f.first(rows).check()
    assert first.t < touch.t == 1 / 3 and miss.kind == "miss"
    for n in (1, 2, 4, 8):
        d = display(f, divisions=n)
        assert diagonal(d, 0) == (-F(1, n * n), None)
        alt = display(f, divisions=n, flip=True)
        assert diagonal(alt, F(1, 2**20))[1] is not None
