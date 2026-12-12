from pathlib import Path

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


ELL = Path(__file__).with_name("ell.json")
ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def test_mesh_alias():
    assert ti.geometry.Mesh is ti.Mesh is ti.lang.mesh.Mesh
    assert ti.Mesh()._create_instance is ti.Mesh._create_instance


@test_utils.test(arch=ARCHS)
def test_storage_and_topology():
    x = np.eye(5, 3, dtype=np.float32)
    cells = np.array([[0, 1, 2, 3]])
    m = ti.geometry.Mesh(x, cells)
    x.fill(4)
    cells[0, 3] = 4
    assert m.positions.to_numpy()[0, 0] == 1
    np.testing.assert_array_equal(m.cells.to_numpy(), [[0, 1, 2, 3]])
    offsets, incident = m.vertex_cells
    np.testing.assert_array_equal(offsets.to_numpy(), [0, 1, 2, 3, 4, 4])
    np.testing.assert_array_equal(incident.to_numpy(), [0, 0, 0, 0])
    assert m.vertex_field(ti.f32).shape == (5,)
    field = m.vertex_field(ti.math.vec3)
    array = ti.Vector.ndarray(3, ti.f32, shape=5)
    for storage in (field, array):
        other = m.with_positions(storage)
        assert other.positions is storage
        assert other.cells is m.cells and other.vertex_cells is m.vertex_cells
    changed = ti.geometry.Mesh(field, cells)
    assert changed.cells is not m.cells
    np.testing.assert_array_equal(changed.cells.to_numpy(), cells)
    with pytest.raises(ValueError, match="vertex count"):
        m.with_positions(x[:4])
    with pytest.raises(ValueError, match="permutation"):
        ti.Mesh(field, cells, vertex_map=[0, 1, 2, 3, 3])
    with pytest.raises(ValueError, match="integer vertex"):
        ti.Mesh(field, [[0, 1, 2, -1]])
    with pytest.raises(TypeError, match="vec3f"):
        m.with_positions(ti.ndarray(ti.f32, (5, 3)))
