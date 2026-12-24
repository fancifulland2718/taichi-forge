"""Check the material and patched mesh paths through the Taichi 1.7.4 entry points."""

import ast
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.lang import mesh as legacy

from tests import test_utils


def test_mesh_implementation_owner():
    assert ti.Mesh is ti.geometry.Mesh is ti.lang.Mesh is legacy.Mesh
    assert ti.MeshInstance is ti.geometry.MeshInstance is legacy.MeshInstance
    assert ti.geometry.MeshMetadata is legacy.MeshMetadata
    assert ti.geometry.MeshBuilder is legacy.MeshBuilder
    assert ti.mesh_local is ti.geometry.mesh_local is ti.lang.misc.mesh_local
    assert (
        ti.mesh_patch_idx is ti.geometry.mesh_patch_idx is ti.lang.misc.mesh_patch_idx
    )
    for obj in (
        ti.Mesh,
        ti.MeshInstance,
        ti.mesh_local,
        ti.mesh_patch_idx,
        legacy.MeshBuilder,
        legacy.MeshMetadata,
        legacy.MeshElementFieldProxy,
    ):
        assert obj.__module__.startswith("taichi_forge.geometry.")
    tree = ast.parse(Path(legacy.__file__).read_text(encoding="utf8"))
    assert not any(
        isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        for n in ast.walk(tree)
    )


@test_utils.test(arch=[ti.cpu, ti.cuda], require=ti.extension.mesh)
def test_old_new_mesh_construction():
    path = (Path(__file__).parents[1] / "assets/ell.json")
    data = json.loads(path.read_text())
    a = ti.Mesh._create_instance(ti.geometry.Mesh.load_meta(str(path)))
    a.verts.place({"x": ti.i32}, reorder=True)
    builder = ti.geometry.MeshBuilder()
    builder.verts.place({"x": ti.i32}, reorder=True)
    b = builder.build(legacy.Mesh().generate_meta(data))
    assert isinstance(a, ti.geometry.MeshInstance)
    assert isinstance(b, legacy.MeshInstance)
    assert type(legacy._TriMesh()) is type(legacy._TetMesh()) is ti.geometry.MeshBuilder
    x = np.arange(len(a.verts), dtype=np.int32)
    result = ti.field(ti.i32, shape=len(a.cells))

    @ti.kernel
    def collect(model: ti.template()):
        for cell in model.cells:
            ti.geometry.mesh_local(model.verts.x)
            z = 0
            for v in cell.verts:
                z += v.x
            result[cell.id] = z

    expected = next(
        r["value"]
        for r in data["relations"]
        if r["from_order"] == 3 and r["to_order"] == 0
    )
    for model in (a, b):
        model.verts.x.from_numpy(x)
        collect(model)
        np.testing.assert_array_equal(
            result.to_numpy(), np.asarray(expected).reshape(-1, 4).sum(1)
        )
        np.testing.assert_array_equal(model.verts.x.to_numpy(), x)
