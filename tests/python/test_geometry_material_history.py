import numpy as np
import pytest
from taichi_forge.examples.features.material_history import replay
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_history():
    replay()


def test_repacked_reference_and_composed_virtual_work():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    t = [[0, 1, 2], [1, 3, 2]]
    points = np.array([[0.25, 0.25, 0], [0.75, 0.75, 0], [0.0, 0, 0]])
    binding = geo.bind_triangles(x, t, np.arange(4), points, source=[41, 7])
    perm = [2, 0, 3, 1]
    new = binding.reordered(perm, face_order=[1, 0], corners=[[2, 1, 0], [1, 2, 0]])
    layout = dict(
        rest=x[perm],
        triangles=[[0, 2, 3], [3, 0, 1]],
        vertex_index=perm,
        points=points,
        source=[7, 41],
    )
    B = np.array([[0.5, 0.25, 0.25, 0], [0, 0.25, 0.25, 0.5], [1.0, 0, 0, 0]])
    v = np.arange(12).reshape(4, 3) ** 2 * 0.1
    j = np.array([0.2, 0.3, -0.5])
    w = np.array([0.2, 0.3, 0.5])
    loads = new.transpose(w[:, None] * j, 4, **layout)
    W = w @ B
    np.testing.assert_allclose(loads, W[:, None] * j)
    np.testing.assert_allclose(
        (loads * v).sum(), (w @ new.gather(v[perm], **layout)) @ j
    )
    np.testing.assert_allclose(np.cross(x, loads).sum(0), np.cross(w @ points, j))
    with pytest.raises(ValueError):
        new.check(**dict(layout, source=[41, 7]))
    with pytest.raises(ValueError):
        binding.reordered([1, 2, 3, 3])
