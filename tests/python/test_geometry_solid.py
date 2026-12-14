import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.compound import CLEAR, HIT, UNKNOWN
from taichi_forge.geometry._queries.triangle import _double_rays
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.solid_exact import refine

from benchmarks.geometry_convex_partition import extrude, fixture
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def native():
    if not _double_rays():
        pytest.skip("solid certificates require native f64")


def box(half=1.0):
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], half)
    return x.astype("f"), t


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_boundary_and_membership():
    native()
    x, t = box()
    body = Solid(x, t).place()
    probes = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1.25, 0.25, -0.25, 0.125, 0.125],
            [1.25, 0.25, -0.25, 0.125, 0],
            [1.25, 0.25, -0.25, 0.5, 0],
            [1, 1, 1, 0, 0],
            [1.5, 1.5, 1.5, 1.0, 0],
        ],
        "f",
    )
    for fn in (body.classify, body.nearest):
        raw = fn(probes)
        np.testing.assert_array_equal(raw.state, [HIT, UNKNOWN, UNKNOWN, CLEAR, HIT, UNKNOWN, HIT])
        limited = fn(probes, exact_budget=1)
        assert limited.state[1] == HIT and limited.refined.sum() == 1 and limited.state[2] == UNKNOWN
        z = fn(probes, exact_budget=9)
        np.testing.assert_array_equal(z.state, [HIT, HIT, HIT, CLEAR, HIT, HIT, HIT])
    assert z.upper2[0] == 0 and z.surface_lower2[0] <= 1 <= z.surface_upper2[0]
    assert z.ambiguous[0] and z.ambiguous[6] and not z.normal_valid[6]
    np.testing.assert_array_equal(z.membership, [1, 1, 0, 0, 0, 1, 0])
    assert z.normal_valid[3]
    np.testing.assert_allclose(z.normal[3], [1, 0, 0])
    with pytest.raises(ValueError):
        Solid(x, t[:-1])
    with pytest.raises(ValueError):
        body.classify(-probes)
    with pytest.raises(ValueError):
        body.nearest(probes, exact_budget=-1)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_through_channel_and_source_corners():
    native()
    v, t = fixture("skew")
    x = v.astype("f")
    order = np.arange(len(t))[::-1]
    asset = Solid(x, t, face_order=order, vertex_map=np.roll(np.arange(len(x)), 3))
    u = asset.place()
    # Below, in and above the opening. Material and an internal construction cut.
    q = np.array(
        [[0, 0, z, 0.0005, 0] for z in [-0.004, 0, 0.003, 0.004]]
        + [[0.01, 0, 0, 0, 0], [0.02, 0.012, 0.004, 0.002, 0]],
        "f",
    )
    h = u.nearest(q, exact_budget=len(q))
    np.testing.assert_array_equal(h.state, [0, 0, 0, 0, 1, 1])
    assert h.membership[4] == HIT and h.surface_lower2[4] > 0 and h.upper2[4] == 0
    assert h.ambiguous[1] and not h.normal_valid[1]
    corners = np.arange(6 * len(t)).reshape(-1, 3, 2)
    uv = u.interpolate(h, corners)
    for i in range(len(q)):
        np.testing.assert_allclose(h.weights[i] @ x[t[h.face[i]]], h.point[i], atol=1e-14)
        np.testing.assert_allclose(uv[i], h.weights[i] @ corners[h.face[i]])
    assert h.normal_valid[-1]
    np.testing.assert_allclose(h.normal[-1], [0, 0, 1])
    with pytest.raises(ValueError):
        asset.place().interpolate(h, corners)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_exact_sign_transformed_thin_shell():
    native()
    x, t = box(2.0**-19)
    asset = Solid(x, t)
    pose = np.array([[0.6, -0.8, 0, 8], [0.8, 0.6, 0, -0.125], [0, 0, 1.5, 0]], "f")
    u = asset.place(pose)
    pose[:] = 0
    with pytest.raises(ValueError):
        asset.place(pose)
    rows = np.array([[8, -0.125, k * 2.0**-20, 2.0**-20, 0] for k in range(-7, 8)], "f")
    exact = np.zeros((len(rows), 11))
    refine(x, t, u.pose, rows, np.arange(len(rows)), exact, True)
    np.testing.assert_array_equal(exact[:, 0], abs(np.arange(-7, 8)) <= 4)
    np.testing.assert_array_equal(exact[:, 3], abs(np.arange(-7, 8)) <= 3)
    for fn in (u.classify, u.nearest):
        raw = fn(rows)
        assert np.all((raw.state == UNKNOWN) | (raw.state == exact[:, 0]))
        h = fn(rows, exact_budget=len(rows))
        np.testing.assert_array_equal(h.state, exact[:, 0])
    np.testing.assert_array_equal(h.membership, exact[:, 3])
    assert np.all(h.surface_lower2 <= exact[:, 5]) and np.all(h.surface_upper2 >= exact[:, 4])
