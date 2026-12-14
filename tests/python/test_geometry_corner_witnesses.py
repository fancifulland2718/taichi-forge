"""Exact quotient fixtures for singular corners and closed interval endpoints."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_fixed_edge_and_endpoint_scatter():
    data = ti.geometry.SurfaceData.box([1, 1, 1])
    order = np.arange(12)[::-1]
    mapping = np.roll(np.arange(8), 3)
    m = data.mesh(vertex_map=mapping, face_order=order)
    x = m.positions
    s = m.faces
    tree = s.build_bvh(x)
    attrs = data.corners(m, features=True, expanded=True)
    attrs.refresh(x)
    force = m.vertex_field(ti.math.vec3)
    dst = ti.Vector.field(10, ti.f32, (2, 6))

    @ti.func
    def check(query: ti.template(), mode: ti.template()):
        for i in range(6):
            # A shared diagonal, hard rim and corner. All hit at exactly t=1.
            o = ti.math.vec3(ti.cast(i % 3 > 0, ti.f32), ti.cast(i % 3 == 2, ti.f32), 3)
            d = ti.math.vec3(0, 0, -2)
            lo, hi = 1.0, 1.0
            if i == 3:
                lo, hi = 0.0, 1.0 - 2.0**-24
            if i == 4:
                lo, hi = 1.0 + 2.0**-23, 1.5
            if i == 5:
                lo, hi = 1.0, 1.5
            h = query.ray_cast(o, d, x, lo, hi)
            shadow = query.occluded(o, d, x, lo, hi)
            uv = ti.math.vec2(0)
            p = ti.math.vec3(0)
            normal = ti.math.vec3(0)
            if h.index >= 0:
                p = s.interpolate(h, x)
                uv = attrs.texcoord(h)
                normal = attrs.normal(h)
                if ti.static(mode == 1):
                    s.scatter_add(h, ti.math.vec3(1, -2, 0.5), force)
            dst[mode, i] = ti.Vector(
                [
                    ti.cast(h.face, ti.f32),
                    ti.cast(shadow, ti.f32),
                    p.x,
                    p.y,
                    p.z,
                    uv.x,
                    uv.y,
                    normal.x,
                    normal.y,
                    normal.z,
                ]
            )

    @ti.kernel
    def run():
        for i in force:
            force[i] = ti.math.vec3(0)
        check(s, 0)
        check(tree, 1)

    run()
    output = dst.to_numpy()
    np.testing.assert_array_equal(output[0], output[1])
    z = output[0]
    # Top chart faces 2/3 precede incident side charts in source order.
    np.testing.assert_array_equal(z[:, 0], [2, 2, 2, -1, -1, 2])
    np.testing.assert_array_equal(z[:, 1], [1, 1, 1, 0, 0, 1])
    active = z[[0, 1, 2, 5]]
    np.testing.assert_array_equal(active[:, 2:5], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]])
    np.testing.assert_allclose(active[:, 5:7], (active[:, 2:4] + 1) / 2, atol=1e-6)
    np.testing.assert_array_equal(active[:, 7:], np.tile([0, 0, 1], (4, 1)))
    F = np.array([1, -2, 0.5])
    expected = np.zeros((8, 3))
    expected[[4, 5, 7]] = np.array([0.5, 0.5, 3.0])[:, None] * F
    np.testing.assert_array_equal(force.to_numpy()[mapping], expected)
    np.testing.assert_allclose(attrs.vertex.to_numpy()[7], [1 / np.sqrt(3)] * 3, atol=1e-6)
    # At the center, opposite closest witnesses have identical gap but not moment.
    assert np.linalg.norm(np.cross([0, 0, 2], F)) == pytest.approx(np.sqrt(20))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_pole_and_seam():
    for mixed in (False, True):
        pole_and_seam(mixed)


def pole_and_seam(mixed):
    data = ti.geometry.SurfaceData.sphere(1, 8, 4)
    m = data.mesh(face_order=np.arange(len(data.triangles))[::-1])
    attrs = data.corners(m)
    s = m.faces._with_ray_precision("mixed") if mixed else m.faces
    tree = s.build_bvh(m.positions)
    attrs.refresh(m.positions)
    out = ti.Vector.field(5, ti.f32, 3)

    @ti.kernel
    def cast():
        for i in range(3):
            o = ti.math.vec3(2, 0.01 * (2 * i - 1), 0.125)
            d = ti.math.vec3(-2, 0, 0)
            if i == 2:
                o = ti.math.vec3(0, 0, 3)
                d = ti.math.vec3(0, 0, -2)
            h = tree.ray_cast(o, d, m.positions, 0.0, 1.0)
            a = s.ray_cast(o, d, m.positions, 0.0, 1.0)
            uv = -1.0
            if h.index >= 0:
                uv = attrs.texcoord(h).x
            out[i] = ti.Vector(
                [
                    uv,
                    ti.cast(a.face, ti.f32),
                    ti.cast(h.face, ti.f32),
                    h.t,
                    ti.cast(tree.occluded(o, d, m.positions, 0.0, 1.0), ti.f32),
                ]
            )

    cast()
    z = out.to_numpy()
    np.testing.assert_array_equal(z[:, 1], z[:, 2])
    assert np.all(z[:, 4] == 1)
    assert 0.99 < z[0, 0] <= 1 and 0 <= z[1, 0] < 0.01
    assert z[2, 1] == 40
    np.testing.assert_allclose(z[2, 0], 0.0625, rtol=0, atol=1e-5)
    # Default f32 division reported 0.99999988 on sm_89, 0.99999994 on x64.
    if mixed and s._policy & 2:
        assert z[2, 3] == 1
    assert 0 <= 1 - z[2, 3] <= 2**-23
