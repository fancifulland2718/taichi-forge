from fractions import Fraction

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry import RadiusIndex

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@ti.kernel
def pairs(m: ti.template(), out: ti.types.ndarray(ti.i32, 2)):
    for i in range(m.n):
        for slot in range(m.stencil):
            b = m.bucket(i, slot)
            for z in range(b.begin, b.end):
                j = m.order[z]
                if m.accepts(i, j, b.cell):
                    out[i, j] += 1


@ti.kernel
def visible_edges(m: ti.template()) -> ti.i32:
    count = 0
    for i in range(m.n):
        lo, hi = m.neighbors(i)
        count += hi - lo
    return count


def source_pairs(m):
    m.check(cached=True)
    # Take independent copies before the next update reuses the same buffers.
    offsets, rows = m.offset.to_numpy(), m.ids.to_numpy()
    group, source = m.group.to_numpy(), m.source.to_numpy()
    return sorted(
        (group[i], source[i], source[j])
        for i in range(m.n)
        for j in rows[offsets[i] : offsets[i + 1]]
    )


def pair_consumer(m):
    counts = ti.field(ti.i32, shape=m.n)
    rows = ti.field(ti.i32, shape=m.capacity)

    @ti.kernel
    def consume():
        for i in range(m.n):
            lo, hi = m.neighbors(i)
            counts[i] = hi - lo
            for z in range(lo, hi):
                rows[z] = m.source[m.ids[z]]

    def read():
        centers = np.repeat(np.arange(m.n), counts.to_numpy())
        groups, sources = m.group.to_numpy(), m.source.to_numpy()
        return sorted(zip(groups[centers], sources[centers], rows.to_numpy()[: len(centers)]))

    return consume, read


@test_utils.test(arch=ARCHS, fast_math=False)
def test_open_ball_motion_rollback_and_short_capacity():
    x = np.array([[0.25, 0, 0], [1.375, 0, 0]], "f")
    g, ids = np.zeros(2, "i"), np.array([17, -5], "i")
    field = ti.Vector.field(3, ti.f32, shape=2)
    m = RadiusIndex(2, 3, 1, closed=False, capacity=2)
    consume, read = pair_consumer(m)
    m.rebuild(x, g, ids)
    assert m.cache() == 0
    saved = []
    for position in (1.125, 1.25, 1.375, 1.125):
        x[1, 0] = position
        field.from_numpy(x)
        m.move(field)
        with pytest.raises(ValueError, match="stale"):
            m.check(cached=True)
        assert m.cache() == (2 if position < 1.25 else 0)
        saved.append(source_pairs(m))
        assert m.cache(consume=consume) == len(saved[-1])
        assert read() == saved[-1]
    both = [(0, -5, 17), (0, 17, -5)]
    assert saved == [both, [], [], both]

    short = RadiusIndex(2, 3, 1, closed=False, capacity=1)
    x[1, 0] = 1.375
    short.rebuild(x, g, ids)
    assert short.cache() == 0
    short.ids.fill(-7)
    short.move(field)
    with pytest.raises(ValueError, match="capacity"):
        short.cache()
    assert not short.cached[None] and visible_edges(short) == 0
    with pytest.raises(ValueError, match="capacity"):
        short.check(cached=True)
    assert short.ids[0] == -7


@test_utils.test(arch=ARCHS, fast_math=False)
def test_unordered_sphere_pairs_reorder_and_failure():
    x = np.zeros((5, 3), "f")
    x[:, 0] = [0, 0, 0.75, 0.875, 0]
    g = np.array([7, 7, 7, 7, -1], "i")
    ids = np.array([9, -3, 4, 8, 9], "i")
    r = np.array([0.25, 0.125, 0.5, 0.25, 0.5], "f")
    field = ti.field(ti.f32, shape=len(x))
    expected = [(7, -3, 9), (7, 4, 8), (7, 4, 9)]
    for closed in (True, False):
        m = RadiusIndex(len(x), 3, 1, unordered=True, closed=closed, buckets=1, capacity=6)
        consume, read = pair_consumer(m)
        for order in (np.arange(5), np.array([4, 2, 1, 3, 0])):
            m.rebuild(x[order], g[order], ids[order])
            assert m.cache() == 6
            candidates = source_pairs(m)
            assert len(set(candidates)) == 6 and all(a < b for _, a, b in candidates)
            assert m.cache(consume=consume) == 6 and read() == candidates
            cases = [(r[order], expected if closed else expected[:2]), (np.full_like(r, 0.125), expected[:2])]
            for values, want in cases:
                field.from_numpy(values)
                assert m.cache(radii=field) == len(want)
                assert source_pairs(m) == want
                assert m.cache(radii=field, consume=consume) == len(want)
                assert read() == want
        field[0] = 0.75  # Invalid even though this group has no other row.
        with pytest.raises(ValueError, match="invalid"):
            m.cache(radii=field, consume=consume)
        assert not read() and not m.cached[None]
        m.rebuild(x[order], g[order], ids[order])
        with pytest.raises(ValueError, match="invalid"):
            m.cache(radii=field)
        assert visible_edges(m) == 0
        m.rebuild(x, np.arange(len(x), dtype="i"), ids)
        assert m.cache(consume=consume) == 0 and not read()
    with pytest.raises(ValueError, match="exclude self"):
        RadiusIndex(2, 3, 1, unordered=True, include_self=True)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_open_spheres_require_resolved_radius_sum():
    x = np.array([[0, 0], [0.5, 0]], "f")
    m = RadiusIndex(2, 2, 1, closed=False, unordered=True, capacity=1)
    m.rebuild(x, np.zeros(2, "i"), np.array([0, 1], "i"))
    r = ti.field(ti.f32, shape=2)
    r.from_numpy(np.array([0.5, 0.0], "f"))
    assert m.cache(radii=r) == 0
    r[1] = 0.125
    assert m.cache(radii=r) == 1
    # 0.5 + 2^-60 rounds to 0.5 even in f64. Do not silently drop the pair.
    r[1] = 2.0**-60
    with pytest.raises(ValueError, match="unresolved"):
        m.cache(radii=r)
    assert visible_edges(m) == 0
    with pytest.raises(ValueError, match="unresolved"):
        m.check(cached=True)
    m.rebuild(x, np.zeros(2, "i"), np.array([0, 1], "i"))
    consume, read = pair_consumer(m)
    with pytest.raises(ValueError, match="unresolved"):
        m.cache(radii=r, consume=consume)
    assert not read() and not m.cached[None]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_short_capacity_hides_previously_nonempty_rows():
    x = np.zeros((4, 2), "f")
    x[:, 0] = [0, 0.25, 0.5, 1.25]
    m = RadiusIndex(4, 2, 1, capacity=11)
    m.rebuild(x, np.zeros(4, "i"), np.arange(4, dtype="i"))
    assert m.cache() == 10
    saved = source_pairs(m)
    field = ti.Vector.field(2, ti.f32, shape=4)
    x[3, 0] = 1
    field.from_numpy(x)
    m.move(field)
    with pytest.raises(ValueError, match="capacity"):
        m.cache()
    assert visible_edges(m) == 0
    with pytest.raises(ValueError, match="capacity"):
        m.check()
    x[3, 0] = 1.25
    field.from_numpy(x)
    m.move(field)
    assert m.cache() == 10 and source_pairs(m) == saved


@test_utils.test(arch=ARCHS, fast_math=False)
def test_consumption_checks_late_errors():
    # The sphere cache is exact. A subsequent fixed-cutoff comparison is
    # unresolved, so returning the successful build count would be wrong.
    x = np.array([[0, 0], [1, 2.0**-40], [0.25, 0]], "f")
    m = RadiusIndex(3, 2, 1, capacity=2)
    radii = ti.field(ti.f32, shape=3)
    radii.fill(0.25)
    marker = ti.field(ti.i32, shape=())
    g, ids = np.zeros(3, "i"), np.arange(3, dtype="i")

    @ti.kernel
    def refine():
        lo, hi = m.neighbors(0)
        marker[None] = hi - lo + m.within(0, 1)

    m.rebuild(x, g, ids)
    calls = []
    report = m._cache_report

    def record_report(require_cached):
        calls.append(require_cached)
        return report(require_cached)

    m._cache_report = record_report
    assert m.cache(radii=radii) == 2
    refine()
    with pytest.raises(ValueError, match="unresolved"):
        m.check(cached=True)
    assert calls == [0, 1]
    calls.clear()
    m.rebuild(x, g, ids)
    marker[None] = 0
    with pytest.raises(ValueError, match="unresolved"):
        m.cache(radii=radii, consume=refine)
    assert calls == [1]
    assert marker[None] == 1 and visible_edges(m) == 0
    m.rebuild(x, g, ids)
    with pytest.raises(RuntimeError, match="during CSR consumption"):
        m.cache(radii=radii, consume=lambda: m.rebuild(x, g, ids))
    assert visible_edges(m) == 0
    m.rebuild(x, g, ids)
    consume, read = pair_consumer(m)
    assert m.cache(radii=radii, consume=consume) == 2
    assert read() == [(0, 0, 2), (0, 2, 0)]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_consumption_capacity_and_recovery():
    for dim in (2, 3):
        x = np.zeros((4, dim), "f")
        x[:, 0] = [0, 0.25, 0.5, 1.25]
        field = ti.Vector.field(dim, ti.f32, shape=4)
        m = RadiusIndex(4, dim, 1, capacity=11)
        m.rebuild(x, np.zeros(4, "i"), np.arange(4, dtype="i"))
        consume, read = pair_consumer(m)
        assert m.cache(consume=consume) == 10
        saved = read()
        assert saved == source_pairs(m)
        x[3, 0] = 1  # Twelve edges, one more than fits.
        field.from_numpy(x)
        m.move(field)
        m.ids.fill(-7)
        with pytest.raises(ValueError, match="capacity"):
            m.cache(consume=consume)
        assert not read() and not m.cached[None] and visible_edges(m) == 0
        assert np.all(m.ids.to_numpy() == -7)
        with pytest.raises(ValueError, match="capacity"):
            m.check(cached=True)
        x[3, 0] = np.inf
        field.from_numpy(x)
        with pytest.raises(ValueError, match="invalid"):
            m.move(field)
        with pytest.raises(ValueError, match="invalid"):
            m.cache(consume=consume)
        assert not read()
        x[3, 0] = 1.25
        field.from_numpy(x)
        m.move(field)
        assert m.cache(consume=consume) == 10
        assert read() == saved


def verify(m, x, g, ids):
    # Exact distances between stored bits. No binning in the oracle.
    points = [[Fraction(float(v)) for v in row] for row in x]
    r2 = Fraction(m.radius) ** 2
    truth = np.zeros((m.n, m.n), "i")
    for i, p in enumerate(points):
        for j, q in enumerate(points):
            if g[i] == g[j] and (m.include_self or i != j):
                d = sum((a - b) ** 2 for a, b in zip(p, q))
                truth[i, j] = d < r2 or (m.closed and d == r2)
    out = np.zeros_like(truth)
    pairs(m, out)
    m.check()
    np.testing.assert_array_equal(out, truth)
    assert m.cache() == truth.sum()
    m.check(cached=True)
    offset = m.offset.to_numpy()
    edges = m.ids.to_numpy()
    source = m.source.to_numpy()
    for i in range(m.n):
        row = edges[offset[i] : offset[i + 1]]
        assert sorted(row) == list(np.flatnonzero(truth[i]))
        assert sorted(source[row]) == sorted(ids[truth[i] != 0])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_cell_collisions_endpoints_and_groups():
    for dim, closed in [(2, False), (3, True)]:
        x = np.zeros((16, dim), "f")
        x[:, 0] = [
            0,
            1,
            np.nextafter(np.float32(1), np.float32(0)),
            np.nextafter(np.float32(1), np.float32(2)),
            -1,
            -0.25,
            0,
            0,
            0,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            2**20,
        ]
        x[6, 1] = 1
        g = np.array([-2] * 7 + [2000000] * 2 + [-2] * 7, "i")
        ids = np.arange(len(g), dtype="i")
        ids[7] = 0
        rng = np.random.default_rng(31)
        order = rng.permutation(len(g))
        x, g, ids = x[order], g[order], ids[order]
        m = RadiusIndex(len(g), dim, 1.0, closed=closed, include_self=not closed, buckets=1, capacity=len(g) ** 2)
        m.rebuild(x, g, ids)
        verify(m, x, g, ids)
        # The source buffers are not aliases. Rebinding and in-place movement
        # invalidate even a previously successful cache.
        field = ti.Vector.field(dim, ti.f32, shape=len(x))
        for p in (x + 0.5, x):
            field.from_numpy(p)
            m.move(field)
            with pytest.raises(ValueError, match="stale"):
                m.check(cached=True)
            verify(m, p, g, ids)
        g = np.arange(len(g), dtype="i")
        m.rebuild(x, g, ids)
        with pytest.raises(ValueError, match="stale"):
            m.check(cached=True)
        verify(m, x, g, ids)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_capacity_and_precision_are_fail_closed():
    x = np.zeros((4, 3), "f")
    g = np.zeros(4, "i")
    ids = np.arange(4, dtype="i")
    m = RadiusIndex(4, 3, 1.0, capacity=11)
    m.rebuild(x, g, ids)
    with pytest.raises(ValueError, match="capacity"):
        m.cache()
    assert not m.cached[None]
    x[1] = [1, 2.0**-40, 0]
    m.rebuild(x, g, ids)
    with pytest.raises(ValueError, match="unresolved"):
        m.cache()
    assert not m.cached[None]
    x[1] = 0
    m.rebuild(x, ids, ids)
    assert m.cache() == 0
    with pytest.raises(ValueError, match="duplicate"):
        m.rebuild(x, g, g)
    with pytest.raises(ValueError, match="invalid"):
        m.check(cached=True)
    m.rebuild(x, g, ids)
    field = ti.Vector.field(3, ti.f32, shape=4)
    x[0, 1] = 2**29
    field.from_numpy(x)
    with pytest.raises(ValueError, match="invalid"):
        m.move(field)
    with pytest.raises(ValueError, match="coordinate"):
        m.rebuild(x, g, ids)
    with pytest.raises(ValueError, match="capacity"):
        RadiusIndex(4, 3, 1, capacity=-1)
    with pytest.raises(ValueError, match="size"):
        RadiusIndex(4, 3, 1, capacity=2**30)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_large_count_guard_rejects_wrapped_total():
    # A synthetic count pass with exactly 2**32 directed edges, without
    # visiting or allocating the edges. A wrapped final offset would be 0.
    n = 65536
    m = RadiusIndex(n, 2, 1, include_self=True, capacity=1)
    m.status[None] = 0
    m.offset.fill(n)
    m.offset[0] = 0
    assert m._check_counts() == 3
    with pytest.raises(ValueError, match="capacity"):
        m.check(cached=True)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_nonperiodic_grid_capacity_boundary():
    # With spacing 1 and radius 1.5, the valid offsets have one or two
    # nonzero components, each +/-1. Count them independently at each site.
    side = 36
    x = np.indices((side,) * 3, dtype=np.int32).reshape(3, -1).T.copy()
    a, b, c = (1 + ((x > 0) & (x < side - 1))).T
    degree = a + b + c + a * b + b * c + a * c
    total = int(degree.sum())
    assert total == 801360
    n = len(x)
    g, ids = np.zeros(n, "i"), np.arange(n, dtype="i")
    for capacity in (total, total - 1):
        m = RadiusIndex(n, 3, 1.5, capacity=capacity)
        m.rebuild(x.astype("f"), g, ids)
        if capacity == total:
            assert m.cache() == total
            m.check(cached=True)
            offsets, rows = m.offset.to_numpy(), m.ids.to_numpy()
            assert offsets[0] == 0 and offsets[-1] == total
            np.testing.assert_array_equal(np.diff(offsets), degree)
            assert rows.min() >= 0 and rows.max() < n
            centers = np.repeat(ids, degree)
            delta = x[centers] - x[rows]
            d2 = np.einsum("ij,ij->i", delta, delta)
            assert np.all((d2 == 1) | (d2 == 2))
            assert len(np.unique(centers.astype(np.int64) * n + rows)) == total
            seen = ti.field(ti.i32, shape=n)

            @ti.kernel
            def consume():
                for i in range(n):
                    lo, hi = m.neighbors(i)
                    seen[i] = hi - lo

            assert m.cache(consume=consume) == total
            np.testing.assert_array_equal(seen.to_numpy(), degree)
            np.testing.assert_array_equal(m.ids.to_numpy(), rows)
        else:
            m.ids.fill(-1)
            with pytest.raises(ValueError, match="capacity"):
                m.cache()
            assert visible_edges(m) == 0 and np.all(m.ids.to_numpy() == -1)
            # No scan took place. Counts stay local to their own rows.
            np.testing.assert_array_equal(m.offset.to_numpy()[1:], degree)
            with pytest.raises(ValueError, match="capacity"):
                m.check(cached=True)
            m.rebuild(x.astype("f"), g, ids)
            with pytest.raises(ValueError, match="capacity"):
                m.cache(consume=lambda: pytest.fail("scan guard must reject before consumption"))
            assert visible_edges(m) == 0 and np.all(m.ids.to_numpy() == -1)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_cached_graph_requires_fresh_edges():
    x = np.array([[0, 0], [0.1, 0], [0.2, 0], [0.8, 0]], "f")
    g = np.array([0, 0, 0, 1], "i")
    ids = np.array([30, 20, 10, 10], "i")
    m = RadiusIndex(4, 2, 0.2, capacity=12)
    m.rebuild(x, g, ids)
    verify(m, x, g, ids)

    @ti.kernel
    def query(out: ti.types.ndarray(ti.i32, 1)):
        for i in range(4):
            lo, hi = m.neighbors(i)
            total = 0
            for j in range(lo, hi):
                total += m.source[m.ids[j]]
            out[i] = total

    builder = ti.graph.GraphBuilder()
    builder.dispatch(query, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i32, ndim=1))
    graph = builder.compile()
    out = ti.ndarray(ti.i32, shape=4)
    graph.run({"out": out})
    np.testing.assert_array_equal(out.to_numpy(), [30, 40, 50, 0])
    g[0] = 1
    m.rebuild(x, g, ids)
    graph.run({"out": out})
    with pytest.raises(ValueError, match="stale"):
        m.check()
    np.testing.assert_array_equal(out.to_numpy(), [0, 0, 0, 0])
    m.rebuild(x, g, ids)
    verify(m, x, g, ids)
    graph.run({"out": out})
    m.check(cached=True)
    np.testing.assert_array_equal(out.to_numpy(), [0, 10, 20, 0])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_move_reuses_only_a_current_directory():
    x = np.array([[0.25, 0], [1.5, 0], [4.25, 0], [5.5, 0]], "f")
    g = np.zeros(len(x), "i")
    ids = np.arange(len(x), dtype="i")
    m = RadiusIndex(len(x), 2, 1.0, capacity=12)
    m.rebuild(x, g, ids)
    assert m.cache() == 0
    field = ti.Vector.field(2, ti.f32, shape=len(x))
    installs = []
    install = m._install

    def record_install():
        installs.append(True)
        install()

    m._install = record_install
    # No cell changes, but the two points are now neighbors.
    x[0, 0] = 0.75
    field.from_numpy(x)
    m.move(field)
    assert not installs
    with pytest.raises(ValueError, match="stale"):
        m.check(cached=True)
    verify(m, x, g, ids)

    # Copy a valid crossing and an invalid row together. Correcting just
    # the invalid row can leave all stored cells equal to the next input.
    x[0, 0] = 4.5
    bad = x.copy()
    bad[-1, 1] = np.inf
    field.from_numpy(bad)
    with pytest.raises(ValueError, match="invalid"):
        m.move(field)
    assert not m.cached[None]
    with pytest.raises(ValueError, match="invalid"):
        m.cache()
    field.from_numpy(x)
    m.move(field)
    assert len(installs) == 1
    verify(m, x, g, ids)

    x[2, 1] = -0.25
    field.from_numpy(x)
    m.move(field)
    assert len(installs) == 2
    verify(m, x, g, ids)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_radius_cache_keeps_stencil_and_bucket_order():
    # Force every cell into the same bucket. Several lanes have multiple
    # hits, others have none. Include coincident rows and a second group.
    # Exercise the high bit of a full mask and the long-bucket fallback.
    for n in (32, 37):
        _check_bucket_order(n)


def _check_bucket_order(n):
    x = np.zeros((n, 3), "f")
    x[:, 0] = (np.arange(len(x)) % 5 - 2) * 0.5
    x[:, 1] = (np.arange(len(x)) % 3 - 1) * 0.25
    x[::7, 2] = -0.5
    g = np.zeros(len(x), "i")
    g[::6] = -1
    m = RadiusIndex(len(x), 3, 1.0, buckets=1, capacity=len(x) ** 2)
    with pytest.raises(ValueError, match="invalid"):
        m.cache()
    m.rebuild(x, g, np.arange(len(x), dtype="i"))
    total = m.cache()
    m.check(cached=True)
    order, cell = m.order.to_numpy(), np.floor(x).astype("i")
    offsets, edges = m.offset.to_numpy(), m.ids.to_numpy()
    assert offsets[0] == 0 and offsets[-1] == total
    for i in range(len(x)):
        delta = x.astype(float) - x[i]
        keep = (g == g[i]) & ((delta * delta).sum(axis=1) <= 1.0)
        keep[i] = False
        slots = (cell - cell[i] + 1) @ np.array([1, 3, 9])
        expected = sorted(order[keep[order]], key=slots.__getitem__)
        np.testing.assert_array_equal(edges[offsets[i] : offsets[i + 1]], expected)
