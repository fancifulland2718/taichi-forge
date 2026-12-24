from fractions import Fraction

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._index.radius import RadiusIndex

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
    with pytest.raises(ValueError, match="overflow"):
        RadiusIndex(46341, 3, 1, capacity=100)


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
