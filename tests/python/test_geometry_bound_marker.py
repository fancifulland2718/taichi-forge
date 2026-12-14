import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_bound_marker():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], "f")
    t = np.array([[0, 1, 2], [2, 1, 3]], "i")
    q = np.array([[0.25, 0.25, 0], [0.75, 0.75, 0]], "f")
    binding = geo.bind_triangles(p, t, np.arange(4), q).reordered(
        [2, 1, 3, 0], face_order=[1, 0], corners=[[1, 0, 2], [2, 1, 0]]
    )
    physical = np.array([2, 0, 1, 3])
    stored = np.array([1, 3, 2, 0])
    mesh = ti.Mesh(p, np.argsort(physical)[t], vertex_map=physical)
    fields = [ti.Vector.field(3, ti.f32, shape=4) for _ in range(3)]
    view = geo.WorldSurface(mesh.faces, 1, *fields, physical_to_row=[stored])
    x = p.copy()
    x[3, 2] = 1.0
    view.x.from_numpy(x[np.argsort(stored)])
    view.v.from_numpy(p[np.argsort(stored)])
    view.update_all()
    table = binding.material_rows(view, capacity=2)
    J = np.array([[[1, 0, 1], [-1, 2, 0]]], "f")
    table.refresh(binding.weights[None].astype("f"), J)
    B = np.array([[0.5, 0.25, 0.25, 0], [0, 0.25, 0.25, 0.5]])
    for method in ("atomic", "stable", "shared"):
        view.out.fill(0)
        table.apply(method=method)
        np.testing.assert_allclose(view.out.to_numpy()[stored], B.T @ J[0])
        np.testing.assert_allclose(table.position.to_numpy()[0], B @ x)
        np.testing.assert_allclose(table.velocity.to_numpy()[0], B @ p)
    other = ti.Mesh(p, np.array([[0, 1, 3], [0, 3, 2]], "i"))
    with pytest.raises(ValueError, match="source topology"):
        binding.material_rows(geo.WorldSurface(other.faces, 1, *fields), capacity=2)
    view.update_all()
    with pytest.raises(ValueError, match="stale"):
        table.apply()
