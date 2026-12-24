import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.scene import Assets, Instances
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.sweep import (
    CLEAR,
    CONTACT,
    INITIAL,
    UNKNOWN,
    sweep,
)
from taichi_forge.geometry._collision.sweep_exact import resolve
from taichi_forge.geometry._core.capabilities import has_f64

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_convex_partition import extrude
from benchmarks.geometry_sweep import bore
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def box(scale=(1, 1, 1)):
    if not has_f64():
        pytest.skip("requires native f64")
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    return Solid(
        (x * scale).astype("f"), t, face_order=np.arange(len(t))[::-1], vertex_map=np.roll(np.arange(len(x)), 2)
    )


def poses(n):
    return np.tile(np.eye(3, 4, dtype="f"), (n, 1, 1))


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_pick_does_not_select_sweep_candidates():
    plate = box((2**-7, 2**-7, 2**-12))
    sleeve = Solid(*shifted())
    p = poses(2)
    p[1, 2, 3] = 2**-8 + 2**-12
    assets = Assets([sleeve, plate])
    world = Instances(assets, [97, 12], [0, 1], p)
    a = np.pi / 32
    q = bore([[4.9, 0], [4.91 * np.cos(a), 4.91 * np.sin(a)]])
    q[:, 5] = 0.005
    rays = q.copy()
    rays[:, 3:6] -= q[:, :3]
    rays[:, 6:] = [0, 1]
    r = world.pick(rays)
    np.testing.assert_array_equal(r.instance, [12, 12])
    np.testing.assert_allclose(r.upper, (2**-8 - float(q[0, 2])) / float(rays[0, 5]), atol=5e-8, rtol=0)
    np.testing.assert_allclose(world.interpolate(r, [s.x[s.t] for s in assets.solids])[:, :2], q[:, :2], atol=1.0e-11)
    h = world.sweep(q)
    np.testing.assert_array_equal(h.instance, [12, 97])
    truth = []
    for s, pose in zip(assets.solids, p):
        placed = s.place(pose)
        ref = np.empty((2, 13))
        resolve(placed, q, np.arange(2), np.zeros(2, int), ref)
        truth.append(ref[:, 2])
        one = sweep(placed, q, exact_budget=2)
        assert np.all(one.lower <= ref[:, 2]) and np.all(one.upper >= ref[:, 1])
    times = np.min(truth, axis=0)
    assert np.all(h.lower <= times) and np.all(times <= h.upper) and np.all(h.safe32 < times)
    assert np.all(h.upper - h.lower <= 2.0**-22)
    np.testing.assert_allclose(times, [0.85442074, 0.02094001], rtol=0, atol=1.0e-8)
    other = Instances(assets, [12, 97], [1, 0], p[::-1])
    other.reorder()
    again = other.sweep(q)
    for key in ("instance", "face", "upper", "weights"):
        np.testing.assert_allclose(getattr(again, key), getattr(h, key), atol=1.0e-12)
    with pytest.raises(ValueError):
        other.interpolate(h, [s.x[s.t] for s in assets.solids])
    moved = p[:1].copy()
    moved[0, 0, 3] = 0.05
    world.update([97], moved)
    assert np.all(world.sweep(q).instance == 12)
    with pytest.raises(ValueError):
        world.interpolate(h, [s.x[s.t] for s in assets.solids])
    assert other.sweep(q).instance[1] == 97
    world.update([97], p[1:], slots=[1])
    tied = world.pick(rays)
    assert tied.ambiguous.all() and np.all(tied.instance == 12)
    assert np.all(world.sweep(q).ambiguous)
    for scale, expected in ((0.5, [CONTACT, CONTACT]), (2.0, [CLEAR, CLEAR])):
        pose = poses(1)
        pose[0, 0, 0] = scale
        world.update([97], pose, slots=[0])
        rows = q.copy()
        rows[:, 5] = 0.0032
        rows[:, [0, 3]] *= scale
        h = world.sweep(rows, exact_budget=2)
        np.testing.assert_array_equal(h.state, expected)
        if scale == 0.5:
            np.testing.assert_allclose(h.upper, [0.01799993, 0.01754271], atol=2.5e-7, rtol=0)
    pose[0, 0, 0] = -1
    with pytest.raises(ValueError):
        world.update([97], pose)
    assert np.all(world.sweep(rows).state == CLEAR)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_whole_scene_prefix_and_retry():
    s = box()
    p = poses(2)
    # First box grazes the sphere. The second is penetrated transversely.
    p[0, 0, 3], p[1, 2, 3] = 1.25, 4
    world = Instances(Assets([s]), [17, 5], [0, 0], p)
    q = np.array([[0, 0.125, -3, 0, 0.125, 7, 0.25, 0]], "f")
    h = world.sweep(q)
    assert h.state[0] == UNKNOWN and h.instance[0] == -1 and 0 < h.safe32[0] < 0.2
    hit = world.sweep(q, exact_budget=1)
    assert hit.refined[0] and hit.instance[0] == 17 and hit.lower[0] <= 0.2 <= hit.upper[0]
    p[:, 2, 3] = [4, 0]
    world.update([17, 5], p)
    h = world.sweep(q)
    assert h.visits[0, 4] > 0 and h.state[0] == CONTACT and h.instance[0] == 5
    assert h.lower[0] <= 0.175 <= h.upper[0]
    limited = world.sweep(q, capacity=1)
    assert limited.visits[0, 5] and limited.state[0] == UNKNOWN and limited.safe32[0] == 0
    retried = world.sweep(np.repeat(q, 2, 0), capacity=1, exact_budget=1)
    assert list(retried.instance) == [5, -1] and list(retried.refined) == [True, False]
    # Overlapping time brackets do not prove a unique surface. The ray
    # reports equal f32 depths even though instance 5 is slightly farther.
    p = poses(2)
    p[1, 2, 3] = 2.0**-26
    world.update([17, 5], p)
    near = world.sweep(q)
    assert near.ambiguous[0] and near.lower[0] <= 0.175 <= near.upper[0]
    ray = np.array([[0, 0.125, -3, 0, 0, 10, 0, 1]], "f")
    reported = world.pick(ray)
    assert reported.instance[0] == 5 and reported.ambiguous[0]
    exact = world.pick(ray, capacity=0, exact_budget=1)
    assert exact.instance[0] == 5 and exact.ambiguous[0]
    world.reorder()
    assert world.sweep(q).instance[0] == near.instance[0]
    q = np.array([[0, 0, 0, 0, 0, 4, 0.25, 0], [0.5, 0.25, -2, 0.5, 0.25, -1.25, 0.25, 0]], "f")
    p[1, 0, 3] = 3
    world.update([17, 5], p)
    h = world.sweep(q, exact_budget=2)
    assert list(h.state) == [INITIAL, CONTACT] and list(h.upper) == [0.0, 1.0]
    assert h.safe32[0] == 0 and h.safe32[1] < 1
    # A strict initial surface overlap is a certificate even if the
    # membership ray through the starting center would be ambiguous.
    q[0, :3] = [0.125, 0.25, -1.125]
    raw = world.sweep(q[:1])
    retry = world.sweep(q[:1], capacity=0, exact_budget=1)
    assert raw.state[0] == INITIAL and raw.instance[0] == 17 and not raw.refined[0]
    assert raw.face[0] == retry.face[0] and not raw.ambiguous[0]
    np.testing.assert_allclose(raw.weights, retry.weights, atol=1.0e-13)
    world.update([5], p[:1])
    both = world.sweep(q[:1])
    assert both.instance[0] == 5 and both.ambiguous[0]


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_clips_culling_replacement_and_large_translation():
    s = box((1, 1, 2**-12))
    # Remove the front cap, leaving the back cap visible only in two-sided mode.
    z = s.x[s.t, 2]
    mask = np.where(z.max(1) < 0, 0, 1)
    a = Assets([s, box((1, 1, 2**-12))], [mask, mask * 2])
    p = poses(1)
    p[0, 0, 3] = 2**20
    world = Instances(a, [13], [0], p)
    r = np.array(
        [
            [2**20, 0.25, -1, 0, 0, 2, 0, 1],
            [2**20, 0.25, 1, 0, 0, 2, -1, 0],
            [2**20, 0.25, 1, 0, 0, 0, -1, 0],
            [2**20, 0.25, -1, 0, 0, 2, 0, 0.5],
        ],
        "f",
    )
    h = world.pick(r, exact_budget=len(r))
    assert list(h.state) == [CONTACT, CONTACT, CLEAR, CLEAR]
    assert not h.front.any() and h.upper[0] == 0.5 + 2**-13 and h.upper[1] == -0.5 + 2**-13
    r[0, 6:] = h.upper[0]
    assert world.pick(r[:1]).state[0] == UNKNOWN
    assert world.pick(r[:1], exact_budget=1).instance[0] == 13
    world.update([13], p, slots=[1])
    assert np.all(world.pick(r, exact_budget=len(r)).state == CLEAR)
    assert world.sweep(np.array([[2**20, 0.25, -1, 2**20, 0.25, 1, 0.01, 0]], "f")).instance[0] == 13
    with pytest.raises(ValueError):
        world.pick(r[:1, :7])


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_exact_orientation_in_mixed_batches():
    assets = Assets([box()])
    ids = [37, 12, 19]
    p = poses(3)
    p[:, 0, 3] = [0, 4, 8]
    tiny = np.float32(2.0**-80)
    up = np.nextafter(tiny, np.float32(1))
    p[1, :, :3] *= tiny
    # The exact determinant is up - tiny. Direct f64 expansion gives -tiny.
    p[2, :, :3] = [[1, 1, tiny], [1, 1, up], [1, 0, 1]]
    world = Instances(assets, ids, [0] * 3, p)
    ray = np.array([[0, 0.25, -3, 0, 0, 1, 0, 8]], "f")
    old = world.pick(ray)
    assert old.instance[0] == 37
    bad = p.copy()
    bad[0, 0, 3] = 20
    for linear in (
        [[1, 1, tiny], [1, 1, up], [0, 1, 1]],  # Negative, rounds to positive.
        [[1, 1, tiny], [1, 1, tiny], [0, 1, 1]],  # Singular, rounds to positive.
        np.diag([-1, 1, 1]),
    ):
        bad[2, :, :3] = linear
        with pytest.raises(ValueError, match="positive determinant"):
            Instances(assets, ids, [0] * 3, bad)
        with pytest.raises(ValueError, match="positive determinant"):
            world.update(ids, bad)
        np.testing.assert_array_equal(world._poses, p)
        assert world.pick(ray).instance[0] == 37
        world.interpolate(old, [assets.solids[0].x[assets.solids[0].t]])
    world.update(ids[::-1], p[::-1])
    np.testing.assert_array_equal(world._poses, p)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_stable_id_ranges_and_failed_refit(monkeypatch):
    assets = Assets([box(), box((1, 1, 0.5))])
    ids = np.array([1000000000, 7, 42, 0, 2147483647], "i")
    p = poses(5)
    p[:, 0, 3] = [12, 4, 0, 16, 8]
    world = Instances(assets, ids, [0] * 5, p)
    world.reorder()
    # A run in storage order can have arbitrary stable IDs and BVH order.
    world.update(ids[1:4], p[3:0:-1], slots=[1, 0, 1])
    p[1:4] = p[3:0:-1].copy()
    rays = np.tile(np.array([0, 0.25, -3, 0, 0, 1, 0, 8], "f"), (5, 1))
    rays[:, 0] = p[:, 0, 3]
    old = world.pick(rays)
    np.testing.assert_array_equal(old.instance, ids)
    np.testing.assert_array_equal(old.upper, [2, 2.5, 2, 2.5, 2])
    for invalid, error in (([7, 7], ValueError), ([7, 42, 7], ValueError), ([7, 9], KeyError), ([9], KeyError)):
        with pytest.raises(error):
            world.update(invalid, poses(len(invalid)))
    np.testing.assert_array_equal(world._poses, p)
    world.interpolate(old, [s.x[s.t] for s in assets.solids])
    world.update(ids[::-2], p[::-2], slots=[1, 1, 1])
    np.testing.assert_array_equal(world.pick(rays).upper, np.full(5, 2.5))
    with pytest.raises(ValueError, match="stale"):
        world.interpolate(old, [s.x[s.t] for s in assets.solids])

    def fail(_):
        raise RuntimeError("injected refit failure")

    monkeypatch.setattr(world._index, "refit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        world.update(ids[1:4], p[1:4])
    with pytest.raises(RuntimeError, match="incomplete update"):
        world.pick(rays)
    with pytest.raises(RuntimeError, match="incomplete update"):
        world.update(ids, p)
