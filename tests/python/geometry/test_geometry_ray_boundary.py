"""Finite-ray membership is independent of rounded t, winding and BVH order."""

import numpy as np

import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_triangle as _geo_ray_triangle
from benchmarks.geometry_ray_boundary import arrays, exact, measure
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_segment_boundary():
    stats = measure(False)
    for key, row in stats["grid"].items():
        assert not any(row[k] for k in ("false_positive", "miss", "box_miss", "scan_wrong", "tree_wrong")), (key, row)
    for key, row in stats["other"].items():
        assert row["miss"] == row["false_positive"] == 0, (key, row)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_held_out_planes():
    # Unrelated normals, translated origin, non-axial directions, t = 1/2.
    rng = np.random.default_rng(9451)
    tri = rng.integers(-200, 201, (2048, 3, 3)).astype(np.float32) / 256
    d = rng.integers(-256, 257, (len(tri), 3)).astype(np.float32) / 256
    d[:, 2] = -2
    a, b, c = tri.transpose(1, 0, 2)
    p = a / 4 + b / 2 + c / 4 - d / 2
    out = ti.ndarray(ti.f32, shape=(len(p), 4))

    @ti.kernel
    def test(
        x: ti.types.ndarray(ti.math.vec3, 2),
        o: ti.types.ndarray(ti.math.vec3, 1),
        v: ti.types.ndarray(ti.math.vec3, 1),
        dst: ti.types.ndarray(ti.f32, 2),
    ):
        for i in range(o.shape[0]):
            ok, t, _, front = _geo_ray_triangle(o[i], v[i], x[i, 0], x[i, 1], x[i, 2], -1.0, 0.5)
            dst[i, 0] = ti.cast(ok, ti.f32)
            dst[i, 1] = t
            dst[i, 2] = ti.cast(front, ti.f32)
            dst[i, 3] = ti.cast(t == 0.5, ti.f32)

    for step in (0, 1, -1):
        o = p.copy()
        if step:
            o[:, 2] = np.nextafter(p[:, 2], np.float32(step * np.inf))
        mask, t = exact(tri, o, d, (-1, 0.5))
        test(arrays(tri), arrays(o), arrays(d), out)
        result = out.to_numpy()
        np.testing.assert_array_equal(result[:, 0], mask)
        np.testing.assert_array_equal(result[mask, 1], t[mask].astype(np.float32))
        normal = np.cross((b - a).astype(float), (c - a).astype(float))
        np.testing.assert_array_equal(result[mask, 2], (normal * d).sum(1)[mask] < 0)
        if step:
            # Some true outside hits round back to the closed endpoint.
            assert ((~mask) & (result[:, 3] > 0)).any()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_opaque_segments():
    from benchmarks.geometry_occlusion import measure

    cases = measure(n=8, count=32, frames=1)
    assert cases["overlap"]["any"]["leaves"] == 1
    assert cases["overlap"]["nearest"]["leaves"] == 8
    assert cases["deep"]["any"]["leaves"] == 8
    assert cases["short"]["any"]["leaves"] == 0
