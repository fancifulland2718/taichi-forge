import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import (
    CLEAR,
    CONTACT,
    INITIAL,
    UNKNOWN,
    sweep,
)
from taichi_forge.geometry._collision.sweep_exact import _enter
from taichi_forge.geometry._core.capabilities import has_f64

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_convex_partition import extrude
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def body(slot=False, thickness=1.0):
    if not has_f64():
        pytest.skip("sweep verification needs f64")
    if slot:
        v = [(-3, -3), (3, -3), (3, 3), (2, 3), (2, -2), (-2, -2), (-2, 3), (-3, 3)]
        x, t = extrude(v, [(0, 1, 4, 5), (1, 2, 3, 4), (0, 5, 6, 7)], 1.0)
    else:
        x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], thickness)
    return Solid(x.astype("f"), t, face_order=np.arange(len(t))[::-1], vertex_map=np.roll(np.arange(len(x)), 2))


def test_clipped_double_root():
    lo, hi = _enter(9, -3, 1, [(1, -3)])
    assert lo * 3 <= 1 <= hi * 3 and hi - lo < 2.0**-100
    assert _enter(9, -3, 1, [(1, -4)]) is None
    assert _enter(0, 0, 1, []) is None


@test_utils.test(arch=ARCHS, offline_cache=False, fast_math=False)
def test_closed_initial_exit_and_reentry():
    u = body(True).place()
    q = np.array(
        [
            [-1.75, 0, 0, 2.25, 0, 0, 0.25, 0],
            [0.25, 0, 0, 2.25, 0, 0, 0.25, 0],
            [0, 0, 0, 0, 0, 0, 0.25, 0],
            [-2.5, 0, 0, 2.25, 0, 0, 0, 0],
            [-1.875, 0, 0, 0, 0, 0, 0.25, 0],
        ],
        "f",
    )
    raw = sweep(u, q)
    assert raw.state[0] == UNKNOWN and raw.safe[0] == 0
    h = sweep(u, q, exact_budget=5)
    np.testing.assert_array_equal(h.state, [INITIAL, CONTACT, CLEAR, INITIAL, INITIAL])
    assert h.touching_at_start[0] and not h.touching_at_start[3:].any()
    assert h.lower[0] == h.upper[0] == 0
    assert u.classify(q[1:2][:, [0, 1, 2, 6, 7]]).state[0] == CLEAR
    assert 0.5 + 0.5 * h.lower[1] <= 7 / 8 <= 0.5 + 0.5 * h.upper[1]
    assert h.safe[1] < 0.75 and h.safe[2] == 1
    assert np.all(h.safe32.astype(float) <= h.safe)


@test_utils.test(arch=ARCHS, offline_cache=False, fast_math=False)
def test_tangent_vertex_edge_and_endpoint():
    u = body().place()
    # Exact isolated double roots at 1/3 on a vertex and 1/2 on an edge.
    q = np.array(
        [
            [1.0625, 1.28125, 1.25, 1.25, 1.1875, 1.25, 0.375, 0],
            [1.0625, 1.34375, 0.125, 1.3125, 1.15625, 0.125, 0.3125, 0],
            [0.25, 0.125, 2, 0.25, 0.125, 1.25, 0.125, 0.125],
            [0.0, 0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 0.0],
            [0.2, 0.3, 2, 0.2, 0.3, -2, 0.25, 0],
            [-0.4, 0.2, 1.25 + 2.0**-22, 0.8, 0.2, 1.25 - 2.0**-22, 0.25, 0],
        ],
        "f",
    )
    q = np.vstack((q, q[1], q[1]))
    q[-2, 6] = np.nextafter(q[-2, 6], np.float32(0))
    q[-1, 6] = np.nextafter(q[-1, 6], np.float32(1))
    expected = np.array([1 / 3, 0.5, 1.0, 0.25, 0.1875, 0.5])
    raw = sweep(u, q)
    assert raw.state[0] == UNKNOWN and raw.state[2] == UNKNOWN
    limited = sweep(u, q, exact_budget=1)
    assert limited.refined.sum() == 1 and limited.state[2] == UNKNOWN
    h = sweep(u, q, exact_budget=len(q))
    np.testing.assert_array_equal(h.state, [1] * 6 + [0, 1])
    assert np.all((h.lower[:6] <= expected) & (h.upper[:6] >= expected))
    assert h.ambiguous[0] and h.ambiguous[1] and h.ambiguous[3]
    assert h.normal_valid[4] and not h.normal_valid[3]
    np.testing.assert_allclose(h.normal[4], [0, 0, 1], atol=1e-10)
    assert h.safe32[0] < 1 / 3 < np.float32(1 / 3).astype(float)
    z = sweep(u, q[4:5], steps=0)
    assert z.state[0] == UNKNOWN and z.safe[0] <= 0.1875
    assert sweep(u, q[4:5], steps=0, exact_budget=1).state[0] == CONTACT
    values = h.interpolate(u.asset.x[u.asset.t])
    np.testing.assert_allclose(values, h.point, equal_nan=True, atol=1e-14)
    with pytest.raises(NotImplementedError):
        sweep(u, q, end_pose=np.eye(3, 4) * 2)
    with pytest.raises(ValueError):
        sweep(u, -q)


@test_utils.test(arch=ARCHS, offline_cache=False, fast_math=False)
def test_thin_wall_and_placement():
    shell = body(thickness=2.0**-18)
    pose = np.eye(3, 4, dtype="f")
    pose[:, 3] = [2**20, -(2**18), 2**16]
    u = shell.place(pose)
    q = np.array([[0.25, 0.125, 1, 0.25, 0.125, -1, 0.125, 0]], "f")
    q[0, :6] += np.tile(pose[:, 3], 2)
    h = sweep(u, q, exact_budget=1)
    root = (1.0 - 0.125 - 2.0**-18) / 2
    assert h.state[0] == CONTACT and h.lower[0] <= root <= h.upper[0]
    assert h.safe[0] < root
    assert (u.classify(q[:, [0, 1, 2, 6, 7]]).state == CLEAR).all()
    assert (u.classify(q[:, 3:]).state == CLEAR).all()


@test_utils.test(arch=ARCHS, offline_cache=False, fast_math=False)
def test_two_bore_paths():
    if not has_f64():
        pytest.skip("requires native f64")
    x, t = shifted()
    u = Solid(x, t).place()
    angle = np.pi / 32
    xy = [[4.9, 0], [4.91 * np.cos(angle), 4.91 * np.sin(angle)]]
    q = (np.array([[*p, -3.2, *p, 3.2, 0.1, 0] for p in xy]) * 0.001).astype("f")
    h = sweep(u, q)
    np.testing.assert_array_equal(h.state, [CLEAR, CONTACT])
    assert h.lower[1] <= 0.026829384418 <= h.upper[1]
    assert h.upper[1] - h.lower[1] <= 2.0**-22 and h.ambiguous[1]
    assert not h.refined.any()
    for cols in ([0, 1, 2, 6, 7], [3, 4, 5, 6, 7]):
        assert np.all(u.classify(q[:, cols]).state == CLEAR)
