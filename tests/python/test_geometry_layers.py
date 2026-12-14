import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._queries.layers import HIT, MISS, UNKNOWN, Rays
from taichi_forge.geometry._queries.triangle import _double_rays
from taichi_forge.geometry._collision.scene import Assets, Instances
from taichi_forge.geometry._collision.solid import Solid

from benchmarks.geometry_convex_partition import extrude
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def fixture():
    if not _double_rays():
        pytest.skip("finite pages require f64")
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    x = x.astype("f")
    x[:, 2] = (x[:, 2] + 1) * 2.0**-17
    s = Solid(x, t, face_order=np.arange(len(t))[::-1], vertex_map=np.roll(np.arange(len(x)), 2))
    p = np.tile(np.eye(3, 4, dtype="f"), (2, 1, 1))
    p[1, 2, 3] = 2.0**-15
    return Instances(Assets([s, Solid(x, t)]), [17, 5], [0, 0], p), p


def ray(d=1.0, z=1.0):
    return np.array([[0, 0.125, -d, 0, 0, z, 0, (d + 2.0) / z]], "f")


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_physical_order_and_rounded_depth():
    world, p = fixture()
    for d, gap in ((1, 2.0**-12), (1, 2.0**-15), (4096, 2.0**-13)):
        p[1, 2, 3] = gap
        world.update([5], p[1:])
        speeds = np.array([0.25, 1.0, 4.0])
        q = np.vstack([ray(d, z) for z in speeds])
        r = Rays(world, q, modes=[2, 2], closed=(False, False))
        h = r.page(2, exact_budget=3)
        assert np.all(h.instance == [17, 5]) and h.front.all()
        assert not h.more.any() and not h.same_depth.any()
        assert np.all(h.depth * speeds[:, None] == [d, d + gap])
        first = r.nearest(exact_budget=3)
        assert first.more.all() and (first.instance == 17).all()
        world.reorder()
        rest = r.page(1, previous=first, active=np.array([True, False, True]), exact_budget=3)
        assert list(rest.rows) == [0, 2] and (rest.instance == 5).all()
        assert np.all(rest.depth[:, 0] * speeds[rest.rows] == d + gap)
        assert r.page(1, previous=rest) is None
        # An instance filter cannot discard the shared asset in the next placement.
        accepted = Rays(world, q, modes=[0, 2])
        assert np.all(accepted.nearest(exact_budget=3).instance == 5)
        assert np.all(accepted.occluded(exact_budget=3).state == HIT)
        if d == 4096:
            old = world.pick(q, capacity=0, exact_budget=3)
            assert np.all(old.instance == 5) and old.ambiguous.all()
            assert np.all(np.nextafter(old.upper.astype("f"), np.float32(np.inf)) > h.depth[:, 1])
        elif gap == 2.0**-15:
            assert list((h.depth[:, 0].astype("f") + np.float32(1.0e-4)) < h.depth[:, 1]) == [True, False, False]
    attrs = h.interpolate([item.x[item.t] for item in world.assets.solids])
    assert np.allclose(attrs, np.array([0, 0.125, 0]), atol=1.0e-14)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_equal_groups_across_pages_and_invalidation():
    world, p = fixture()
    world.update([5], p[:1])
    # Same instance and depth on a triangulation edge is delivered twice.
    # Distinct coincident instances must survive consumer-side edge grouping.
    q = np.repeat(ray(), 2, axis=0)
    q[0, 1] = 0
    r = Rays(world, q, modes=[2, 2])
    partial = r.page(1, exact_budget=1)
    assert list(partial.state) == [HIT, UNKNOWN] and list(partial.count) == [1, 0]
    assert partial.more[0] and not partial.more[1]
    retry = r.page(1, previous=partial, exact_budget=2)
    assert list(retry.same_depth[:, 0]) == [True, False]
    assert list(retry.instance[:, 0]) == [5, 5]
    hits = r.page(4, exact_budget=2)
    assert list(hits.instance[0]) == [5, 5, 17, 17]
    assert list(hits.same_depth[0]) == [False, True, True, True]
    assert list(hits.instance[1]) == [5, 17, -1, -1]
    assert hits.face[0, 0] < hits.face[0, 1]
    assert np.array_equal(hits.face[0, :2], hits.face[0, 2:])
    other = Instances(world.assets, [17, 5], [0, 0], p)
    with pytest.raises(ValueError):
        Rays(other, q).page(1, previous=partial)
    world.update([5], p[1:], slots=[1])
    with pytest.raises(ValueError):
        r.page(1, previous=partial)
    with pytest.raises(ValueError):
        hits.interpolate([s.x[s.t] for s in world.assets.solids])
    assert Rays(other, q).page(4, exact_budget=2).count[1] == 4
    with pytest.raises(ValueError):
        Rays(other, q).page(0)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_interval_shadow_and_same_instance_successor():
    world, p = fixture()
    r = ray()
    h = Rays(world, r).page(4)
    assert list(h.instance[0]) == [17, 17, 5, 5]
    assert list(h.front[0]) == [True, False, True, False]
    assert np.all(h.depth[0] == 1.0 + np.arange(4) * 2.0**-16)
    # A rejected front surface can expose the very same shell's back.
    a = Rays(world, r, modes=[1, 0])
    b = a.page(1)
    successor = a.page(1, previous=b)
    assert successor.instance[0, 0] == 17 and not successor.front[0, 0]
    any_hit = a.occluded()
    assert any_hit.state[0] == HIT and any_hit.early[0]
    with pytest.raises(ValueError):
        a.page(1, previous=any_hit)
    # Closed contact remains active even when the entire asset is excluded.
    assert Rays(world, r, modes=[0, 0]).occluded().state[0] == MISS
    motion = np.array([[0, 0.125, -1, 0, 0.125, 1, 0.01, 0]], "f")
    assert world.sweep(motion, exact_budget=1).instance[0] == 17
    q = np.repeat(r, 5, axis=0)
    q[:, 6:] = [[0, 1], [1, 1], [1, 1.25], [0, 1.0 - 2.0**-20], [0, 1.0 + 2.0**-16]]
    for closed, expected in [
        ((True, True), [1, 1, 1, 0, 1]),
        ((False, False), [0, 0, 0, 0, 1]),
        ((True, False), [0, 0, 1, 0, 1]),
    ]:
        rays = Rays(world, q, modes=[2, 0], closed=closed)
        assert list(rays.occluded(exact_budget=5).state) == expected
        assert list(rays.nearest(exact_budget=5).state) == expected
    q = ray()
    q[0, :] = [0.375, 0.125, 1, 0.125, 0, 1, -2, 0]
    assert Rays(world, q, modes=[2, 2]).nearest().depth[0, 0] == -1.0
