import json
from pathlib import Path

import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils


@pytest.mark.parametrize("reorder", [True, False])
@test_utils.test(arch=[ti.cpu, ti.cuda], require=ti.extension.mesh, offline_cache=False)
def test_reverse_mesh_iteration_and_index_conversion(reorder):
    data = json.loads((Path(__file__).parents[1] / "assets/ell.json").read_text())
    vertices = next(elem for elem in data["elements"] if elem["order"] == 0)
    n = vertices["num"]
    perm = np.roll(np.arange(n), 3)
    vertices["g2r_mapping"] = perm.tolist()
    vertices["l2r_mapping"] = perm[vertices["l2g_mapping"]].tolist()
    builder = ti.geometry.MeshBuilder()
    builder.verts.place({"weight": ti.f32}, reorder=reorder, needs_grad=True)
    mesh = builder.build(ti.lang.mesh.Mesh().generate_meta(data))
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    values = np.arange(1, n + 1, dtype=np.float32)
    mesh.verts.weight.from_numpy(values)

    @ti.kernel
    def energy(use_mesh: ti.template()):
        if ti.static(use_mesh):
            for v in mesh.verts:
                loss[None] += v.weight * v.weight
        else:
            for i in range(n):
                loss[None] += mesh.verts.weight[i] * mesh.verts.weight[i]

    for use_mesh in (True, False):
        with ti.ad.Tape(loss):
            energy(use_mesh)
        assert loss[None] == values @ values
        np.testing.assert_array_equal(mesh.verts.weight.grad.to_numpy(), 2 * values)
        assert mesh.verts.weight.grad[0] == 2
