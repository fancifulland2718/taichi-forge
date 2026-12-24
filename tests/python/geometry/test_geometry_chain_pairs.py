import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._paths.chain_pairs import KEEP, ONE_RING, SHARED, TOO_FAR, UNRESOLVED, ChainPairs

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS
from tests.python.geometry.test_geometry_chain import make


def wire(p, r, w=1):
    a = make(p, np.column_stack((np.arange(len(p) - 1), np.arange(1, len(p)))), [0, len(p) - 1], [r], w)
    a.update_all()
    return a


def balls(centers, r):
    fields = [ti.Vector.field(3, ti.f32, shape=len(centers)) for _ in range(3)]
    fields[0].from_numpy(np.asarray(centers, "f"))
    return (*fields, [r])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_folded_sphere():
    p = np.array([[-80, -150, 0], [-80, 150, 0], [80, 150, 0], [80, -150, 0]], "f")
    centers = np.array([[0, 0, 0], [3, 0, 0]], "f")
    for subdivide, reverse in ((False, False), (True, True)):
        x = p
        if subdivide:
            x = np.stack((p[0], p[:2].mean(0), p[1], p[2], p[2:].mean(0), p[3]))
        if reverse:
            x = x[::-1].copy()
        a = wire(x, 18, 2)
        b = balls(centers, 70)
        count = 8 if subdivide else 4
        for indexed in (False, True):
            q = ChainPairs(a, capacity=count, balls=b, indexed=indexed, order=np.arange(2 * len(a.edges))[::-1])
            q.run()
            assert q.pairs.require() == count
            assert np.all(q.reason.to_numpy() == KEEP)
            rows = q.pairs.rows.to_numpy()
            params = q.params.to_numpy()
            for w in range(2):
                support = set()
                for k, (i, j) in enumerate(rows):
                    if i != w:
                        continue
                    e = a.edges[j % len(a.edges)]
                    t = params[k, 1]
                    y = np.array([1 - t, t]) @ x[e]
                    assert q.gap[k] == pytest.approx(abs(y[0] - centers[w, 0]) - 88)
                    support.add(tuple((node, wt) for node, wt in zip(e, [1 - t, t]) if wt))
                assert len(support) == 2
            a.out.fill(0)
            b[2].fill(0)
            q.apply(2.0)
            np.testing.assert_allclose(b[2].to_numpy(), 0, atol=1e-6)
            assert abs(a.out.to_numpy()).sum() == 2 * count
            a.out.fill(7)
            a.update_all()
            q.apply(1.0)
            np.testing.assert_array_equal(a.out.to_numpy(), 7)
            with pytest.raises(ValueError):
                q.pairs.require()
    # A single nearest row would discard a contacting arm.
    base = wire(p, 18)

    @ti.kernel
    def shifted() -> ti.math.vec2:
        h = base.sphere(0, 0, ti.Vector([3.0, 0.0, 0.0]), 70.0)
        return ti.Vector([ti.cast(h.sample.segment, ti.f32), h.gap])

    np.testing.assert_allclose(shifted(), [2, -11])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_self_witness_and_work():
    x = np.array([[-2, 0, 0], [2, 0, 0], [0, -2, 1], [0, 2, 1]], "f")
    v = np.array([[0, 0, 1], [1, 0, 3], [0, 1, -1], [1, 2, 1]], "f")
    a = wire(x, 0.5)
    a.v.from_numpy(v)
    q = ChainPairs(a, capacity=3, reject_shared=True, indexed=True)
    q.run()
    assert q.pairs.require() == 3
    assert sorted(q.reason.to_numpy()) == [KEEP, SHARED, SHARED]

    @ti.kernel
    def work() -> ti.f32:
        total = 0.0
        for i in range(3):
            h = q.witness(i)
            if h.valid and h.normal_valid:
                total += (h.v - h.u).dot(2.0 * h.normal)
        return total

    q.apply(2.0)
    f = a.out.to_numpy().astype(float)
    np.testing.assert_allclose(f[:, 2], [-1, -1, 1, 1])
    np.testing.assert_allclose(f.sum(0), 0)
    np.testing.assert_allclose(np.cross(x - [2.3, 1.2, 0.1], f).sum(0), 0, atol=1.0e-12)
    assert work() == (v * f).sum() == -4
    reject = ChainPairs(a, capacity=3, reject_shared=True, reject_ring=True)
    reject.run()
    assert sorted(reject.reason.to_numpy()) == [SHARED, SHARED, ONE_RING]
    for y in ([[0, -2, 0], [0, 2, 0]], [[-2, 0, 0], [2, 0, 0]], [[-2, 0, 0.5], [2, 0, 0.5]]):
        x[2:] = y
        a.x.from_numpy(x)
        a.update_all()
        q.run()
        assert q.pairs.require() == 3
        assert not q.direction.to_numpy().any()
        assert np.sum(q.reason.to_numpy() == KEEP) == 1
        a.out.fill(0)
        q.apply(1.0)
        np.testing.assert_array_equal(a.out.to_numpy(), 0)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_swept_candidate_only():
    # Sphere moves from y=-3 to y=3, closed segment on the x axis.
    a = wire([[-1, 0, 0], [1, 0, 0]], 0.5)
    b = balls([[0, -3, 0]], 0.5)
    q = ChainPairs(a, capacity=1, balls=b, indexed=True)
    for y in (-3, 3):
        b[0][0] = [0, y, 0]
        a.update_all()
        q.run()
        assert q.pairs.require() == 0

    # Hull of both endpoints. One path crosses at t=1/3. The other
    # grazes the box corner but never gets closer than sqrt(.8**2+.8**2).
    @ti.kernel
    def sweep(x: ti.f32, z: ti.f32):
        start = ti.Vector([x, -3.0, z])
        end = ti.Vector([x, 3.0, z])
        q.pairs.left.boxes[0] = ti.min(start, end) - 0.5
        q.pairs.left.boxes[1] = ti.max(start, end) + 0.5
        a.update(0, 1)

    for x, z in ((0.0, 0.0), (1.8, 0.8)):
        sweep(x, z)
        q.pairs.run()
        assert q.pairs.require() == 1
    for y, g in ((-1.0, 0.0), (0.0, -1.0)):
        b[0][0] = [0, y, 0]
        a.update_all()
        q.run()
        assert q.pairs.require() == 1 and q.gap[0] == g
    b[0][0] = [1.8, 0.8, 0]
    a.update_all()
    q.run()
    assert q.pairs.require() == 1 and q.reason[0] == TOO_FAR


@test_utils.test(arch=ARCHS, fast_math=False)
def test_reject_incomplete_batch():
    a = wire([[0, 0, 0], [1, 0, 0], [2, 0, 0]], 0.25, 2)
    b = balls([[1, 0.5, 0], [1, 0.5, 0]], 0.25)
    a.out.fill(9)
    b[2].fill(8)

    @ti.kernel
    def reset():
        a.update(1, 1)

    for capacity in (3, 4):
        q = ChainPairs(a, balls=b, capacity=capacity, indexed=True)
        q.count()
        if capacity == 4:
            reset()
        q.emit()
        q.apply(1.0)
        np.testing.assert_array_equal(q.pairs.report(), [1 if capacity == 3 else 2, 4])
        np.testing.assert_array_equal(a.out.to_numpy(), 9)
        np.testing.assert_array_equal(b[2].to_numpy(), 8)
    q.run()
    assert q.pairs.require() == 4
    q.apply(1.0)
    np.testing.assert_allclose(b[2].to_numpy(), [[8, 10, 8]] * 2)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_parallel_midpoint_cannot_reject_contact():
    e = 2.0**-25
    for b, c, d, r, expected, t, recheck in (
        ([1, 0, 0], [0, 2.0**-5 - e, 0], [1, 2.0**-5 + 3 * e, 0], 2.0**-6, -e, 0.0, False),
        ([1, 0, 0], [0, -e, 0], [1, 3 * e, 0], 2.0**-28, -(2.0**-27), 0.25, False),
        # Here the two large cross products nearly cancel. Keep the wide
        # recheck and the unresolved path when native f64 is unavailable.
        ([8, 1, 0], [0, 2*e, 0], [8, 1-6*e, 0], 2.0**-28, -(2.0**-27), 0.25, True),
    ):
        a = make([[0, 0, 0], b, c, d], [[0, 1], [2, 3]], [0, 1, 2], [r, r])
        a.update_all()
        for indexed in (False, True):
            q = ChainPairs(a, capacity=1, indexed=indexed)
            q.run()
            assert q.pairs.require() == 1 and q.direction[0] == 0
            if q.wide or not recheck:
                assert q.reason[0] == KEEP
                assert q.gap[0] == expected
                np.testing.assert_array_equal(q.params[0], [t, t])
            else:
                assert q.reason[0] == UNRESOLVED
            q.apply(1.0)
            np.testing.assert_array_equal(a.out.to_numpy(), 0)
        masked = ChainPairs(a, capacity=1)
        masked.wide = False
        masked.run()
        assert masked.pairs.require() == 1 and masked.reason[0] == (UNRESOLVED if recheck else KEEP)
        if not recheck:
            np.testing.assert_array_equal(masked.params[0], [t, t])
            assert masked.gap[0] == expected
        masked.apply(1.0)
        np.testing.assert_array_equal(a.out.to_numpy(), 0)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_chain_recheck_retains_cross_product():
    from taichi_forge.geometry._paths.chain_pairs import _recheck

    @ti.kernel
    def crossing(u: ti.math.vec3, v: ti.math.vec3) -> ti.types.vector(3, ti.f64):
        st, distance = _recheck(-u, u, -v, v)
        return ti.Vector([st.x, st.y, distance])

    # The two integer products differ by one but round to the same f32.
    np.testing.assert_array_equal(crossing([8193, 8192, 0], [8192, 8191, 0]), [0.5, 0.5, 0])
