"""One physical shell for contact, chart sampling and finite shadows."""

import sys
import taichi_forge as ti


def build():
    data = ti.geometry.SurfaceData.washer(0.35, 1, 0.12, 16)
    mesh = data.mesh()
    s = mesh.faces
    attrs = data.corners(mesh)
    tree = s.build_bvh(mesh.positions)
    force = mesh.vertex_field(ti.math.vec3)
    result = ti.Vector.field(7, ti.f32, shape=2)
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def sample(x: vec):
        for j in force:
            force[j] = ti.math.vec3(0)
        for i in result:
            o = ti.math.vec3(0.03 + 0.6 * i, 0.06, 1)
            d = ti.math.vec3(0, 0, -2)
            hit = tree.closest_point(o, x)
            s.scatter_add(hit, ti.math.vec3(0, 0, -1), force)
            ray = tree.ray_cast(o, d, x, 0.0, 1.0)
            uv = ti.math.vec2(-1.0)
            normal = ti.math.vec3(0)
            if ray.index >= 0:
                uv = attrs.texcoord(ray)
                normal = attrs.normal(ray)
            result[i] = ti.Vector(
                [
                    ti.cast(ray.face, ti.f32),
                    uv.x,
                    uv.y,
                    normal.x,
                    normal.y,
                    normal.z,
                    ti.cast(tree.occluded(o, d, x, 0.0, 0.5), ti.f32),
                ]
            )

    graph = ti.graph.GraphBuilder()
    p = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.math.vec3, ndim=1)
    attrs.append_refresh(graph, p)
    tree.append_refit(graph, p)
    graph.dispatch(sample, p)
    replay = graph.compile()

    def jit(x):
        attrs.refresh(x)
        tree.refit(x)
        sample(x)

    return data, attrs, force, result, jit, lambda x: replay.run(dict(x=x))


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False)
    assert ti.cfg.arch == arch
    data, attrs, force, result, jit, step = build()
    x = ti.Vector.ndarray(3, ti.f32, len(data.positions))
    for slope in (0.0, 0.25, -0.4, 0.0):
        v = data.positions.copy()
        v[:, 2] += slope * v[:, 0]
        x.from_numpy(v)
        step(x)
        print(result.to_numpy(), force.to_numpy().sum(axis=0))
