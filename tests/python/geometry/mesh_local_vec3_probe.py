"""Small CUDA MeshTaichi control. Run with and without --local."""

import sys
from pathlib import Path

import taichi_forge as ti

ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
mesh = ti.Mesh._create_instance(ti.Mesh.load_meta(str(Path(__file__).parents[1] / "assets/ell.json")))
mesh.verts.place({"pos": ti.math.vec3}, reorder=True)
centers = ti.Vector.field(3, ti.f32, shape=len(mesh.faces))


@ti.kernel
def gather(local: ti.template()):
    if ti.static(local):
        ti.mesh_local(mesh.verts.pos)
    for face in mesh.faces:
        for j in range(face.verts.size):
            centers[face.id] += face.verts[j].pos / 3.0


gather("--local" in sys.argv)
ti.sync()
print("ok")
