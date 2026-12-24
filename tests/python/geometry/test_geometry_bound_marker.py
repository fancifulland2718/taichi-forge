import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_bound_marker():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], "f")
    t = np.array([[0, 1, 2], [2, 1, 3]], "i")
    q = np.array([[0.25, 0.25, 0], [0.75, 0.75, 0]], "f")
    binding = ti.geometry.bind_triangles(p, t, q).reordered(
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
    table = ti.geometry.MaterialRows.from_binding(view, binding, capacity=2)
    J = np.array([[[1, 0, 1], [-1, 2, 0]]], "f")
    table.refresh(J)
    B = np.array([[0.5, 0.25, 0.25, 0], [0, 0.25, 0.25, 0.5]])
    for method in ("atomic", "stable", "shared"):
        view.out.fill(0)
        table.apply(method=method)
        np.testing.assert_allclose(view.out.to_numpy()[stored], B.T @ J[0])
        np.testing.assert_allclose(table.position.to_numpy()[0], B @ x)
        np.testing.assert_allclose(table.velocity.to_numpy()[0], B @ p)
    other = ti.Mesh(p, np.array([[0, 1, 3], [0, 3, 2]], "i"))
    with pytest.raises(ValueError, match="source topology"):
        ti.geometry.MaterialRows.from_binding(geo.WorldSurface(other.faces, 1, *fields), binding, capacity=2)
    view.update_all()
    with pytest.raises(ValueError, match="stale"):
        table.apply()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_live_material_fields():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f")
    t = np.array([[0, 1, 2]], "i")
    q = np.array([[0.25, 0.25, 0], [0.5, 0.25, 0]], "f")
    b = ti.geometry.bind_triangles(p, t, q)
    np.testing.assert_array_equal(b.gather(p, rest=p, triangles=t, points=q), q)
    b = b.reordered([2, 0, 1], corners=[[1, 2, 0]])
    x, v, out = [ti.Vector.field(3, ti.f32, shape=3) for _ in range(3)]
    with pytest.raises(ValueError, match="aliased"):
        ti.geometry.MaterialRows.from_fields(b, x, v, x)
    with pytest.raises(ValueError, match="covered"):
        missing = ti.geometry.bind_triangles(p, t, q + 1)
        ti.geometry.MaterialRows.from_fields(missing, x, v, out)
    with pytest.raises(ValueError, match="capacity"):
        ti.geometry.MaterialRows.from_fields(b, x, v, out, capacity=1)

    rows = ti.geometry.MaterialRows.from_fields(b, x, v, out)
    loads = np.array([[1, -2, 3], [2, 1, 4]], "f")
    B = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]])
    rows.refresh(loads)
    for step, method in enumerate(("atomic", "stable", "shared")):
        p[1, 2] = step
        velocity = p + [1, 2, 3]
        x.from_numpy(p)
        v.from_numpy(velocity.astype("f"))
        out.fill(1)
        rows.apply(method=method)
        force = out.to_numpy() - 1
        sampled = rows.velocity.to_numpy()[0]
        np.testing.assert_array_equal(rows.position.to_numpy()[0], B @ p)
        np.testing.assert_array_equal(sampled, B @ velocity)
        np.testing.assert_array_equal(force, B.T @ loads)
        assert np.sum(sampled * loads) == np.sum(velocity * force)
    rows.replace(b.indices, b.face, [-1, -1])
    with pytest.raises(ValueError, match="weights"):
        rows.refresh(loads)
