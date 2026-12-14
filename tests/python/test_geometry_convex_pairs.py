import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import Piece
from taichi_forge.geometry._collision.compound import CLEAR, HIT, UNKNOWN, Compound
from taichi_forge.geometry._collision.convex_pairs import clearance
from taichi_forge.geometry._queries.triangle import _double_rays

from benchmarks.geometry_convex_partition import build, extrude
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


def box(sides=(1, 1, 1), center=(0, 0, 0)):
    if not _double_rays():
        pytest.skip("requires native f64")
    x, t = extrude([(-1, -1), (1, -1), (1, 1), (-1, 1)], [(0, 1, 2, 3)], 1.0)
    return Piece((x * sides + center).astype("f"), t, (), ())


def poses(n):
    return np.tile(np.eye(3, 4, dtype="f"), (n, 1, 1))


def reconstruct(h, i, a, b, pa, pb, v):
    w = h.weights[i]
    assert w.min() >= 0 and abs(w.sum() - 1) < 1.0e-14
    keep = w > 0
    ia, ib, end = h.keys[i, keep].T
    t = w[keep] @ end
    assert t == pytest.approx(h.fraction[i]) and 0 <= t <= 1
    xa = a[h.blocks[i, 0]].vertices.astype(float) @ pa[:, :3].T + pa[:, 3]
    xb = b[h.blocks[i, 1]].vertices.astype(float) @ pb[:, :3].T + pb[:, 3]
    np.testing.assert_allclose(w[keep] @ xa[ia] + t * v, h.point_a[i], rtol=0, atol=2.0e-14)
    np.testing.assert_allclose(w[keep] @ xb[ib], h.point_b[i], rtol=0, atol=2.0e-14)
    u = h.point_a[i] - h.point_b[i]
    length = np.linalg.norm(u)
    assert length <= h.upper[i] + 2.0e-14
    if h.lower[i] > 0:
        projected = ((xa @ u).min() + min(0.0, u @ v) - (xb @ u).max()) / length
        assert projected >= h.lower[i] - 2.0e-12


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_euclidean_certificate_swap_and_closed_margin():
    p = poses(5)
    p[1, :, 3] = [2.0 + 3 / 1024, 2.0 + 4 / 1024, 0.0]
    p[2, 0, 3] = 2.0
    p[3, 0, 3] = 1.0
    p[4, :, :3] *= 0.25
    parts = [box()]
    c = Compound(parts, 1, p)
    pairs = np.array([[0, 1], [1, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 0]])
    q = np.zeros((len(pairs), 4), "f")
    q[:3, 3] = np.array([4.5, 4.5, 5.0]) / 1024
    raw = clearance(c, c, pairs, q)
    assert list(raw.state[:4]) == [CLEAR, CLEAR, UNKNOWN, UNKNOWN]
    assert not raw.intersect[3]
    assert raw.converged[3] and raw.pending[3] == 0.0
    h = clearance(c, c, pairs, q, exact_budget=len(q))
    assert list(h.state) == [CLEAR, CLEAR, HIT, HIT, HIT, HIT, HIT]
    assert h.intersect[3:].all() and h.converged.all()
    assert np.all(h.lower[:3] <= 5 / 1024) and np.all(h.upper[:3] >= 5 / 1024)
    np.testing.assert_allclose(h.axis[:2], [[-0.6, -0.8, 0], [0.6, 0.8, 0]], atol=1.0e-12)
    for i, (a, b) in enumerate(pairs):
        reconstruct(h, i, parts, parts, p[a], p[b], np.zeros(3))
    assert np.sum(clearance(c, c, pairs, q, exact_budget=1).refined) == 1
    with pytest.raises(ValueError):
        clearance(c, c, pairs, -q)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_square_stroke_not_endpoints_or_hull():
    pin = [box((0.00075, 0.00075, 0.001))]
    plate = [Piece(v.vertices.astype("f"), v.triangles, (), ()) for v in build("hole").pieces]
    p = poses(4)
    p[1, :2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    p[2:] = p[1]
    p[:3, 2, 3] = -0.006
    p[3, 2, 3] = 0.006
    a, b = Compound(pin, 1, p), Compound(plate, 1)
    pairs = np.column_stack([np.arange(4), np.zeros(4, "i")])
    q = np.zeros((4, 4), "f")
    q[:2, 2] = 0.012
    h = clearance(a, b, pairs, q, exact_budget=4)
    assert list(h.state) == [CLEAR, HIT, CLEAR, CLEAR]
    assert b.overlaps(np.array([[0.0, 0.0, 0.0, 0.00075, 0.0]], "f")).state[0] == CLEAR
    assert h.intersect[1] and h.ambiguous[0] and 0 < h.fraction[1] < 1
    expected = float(np.float32(0.001)) - float(np.float32(0.00075))
    assert h.lower[0] <= expected <= h.upper[0]
    for i in range(4):
        reconstruct(h, i, pin, plate, p[i], poses(1)[0], q[i, :3].astype(float))
    early = clearance(a, b, pairs, q, decision=True, exact_budget=4)
    assert np.array_equal(early.state, h.state)
    assert early.work[1, 0] < len(plate) and early.work[0, 1] == 0
    limited = clearance(a, b, pairs, q, steps=1)
    assert limited.state[1] == UNKNOWN and not limited.converged[1] and limited.pending[1] == 0
    resolved = clearance(a, b, pairs, q, steps=1, exact_budget=len(q))
    assert np.array_equal(resolved.state, h.state)
    assert resolved.refined[1] and resolved.intersect[1]
    # A competing block cannot be discarded just because a witness exists.
    assert limited.work[1, 4] > 1
    # The f32 representation of -4 mm is still outside the stored lip.
    # A final dyadic displacement makes this an exact endpoint touch.
    p[1, 2, 3] = -0.004
    a.update(p)
    lip = np.zeros((1, 4), "f")
    assert clearance(a, b, pairs[1:2], lip).lower[0] > 0
    lip[0, 2] = -float(p[1, 2, 3]) - float(np.float32(0.003)) - float(np.float32(0.001))
    edge = clearance(a, b, pairs[1:2], lip, exact_budget=1)
    assert edge.state[0] == HIT and edge.fraction[0] == 1.0
    p[0, 0, 3] = 0.0003
    a.update(p)
    assert clearance(a, b, pairs, q, exact_budget=4).state[0] == HIT


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_interior_edges_and_thin_faces():
    # A and B have exposed edges with interior projections. Their long
    # directions form an oblique angle. Analytic separation is vertical.
    a = box((1.0, 0.125, 0.125))
    b = box((1.0, 0.125, 0.125))
    p = poses(1)
    p[0, :3, :3] = [[1, 0, 0], [0, 1, -1], [0, 1, 1]]
    r = poses(1)
    r[0, :3, :3] = [[0.5, 1, -1], [1, -0.5, 0.5], [0, 1, 1]]
    r[0, 2, 3] = 0.625
    if np.linalg.det(r[0, :, :3]) < 0:
        r[0, :, 0] *= -1
    h = clearance(Compound([a], 1, p), Compound([b], 1, r), [[0, 0]], np.zeros((1, 4), "f"), exact_budget=1)
    assert h.lower[0] <= 0.125 <= h.upper[0] and h.state[0] == CLEAR
    np.testing.assert_allclose(h.point_a[0], [0, 0, 0.25], atol=2.0e-10)
    np.testing.assert_allclose(h.point_b[0], [0, 0, 0.375], atol=2.0e-10)
    reconstruct(h, 0, [a], [b], p[0], r[0], np.zeros(3))
    leaf = box((1.0, 1.0, 2.0**-16))
    p = poses(2)
    p[1, 2, 3] = 2.0**-15 + 2.0**-22
    c = Compound([leaf], 1, p)
    q = np.array([[0, 0, 0, 2.0**-22]], "f")
    h = clearance(c, c, [[0, 1]], q, exact_budget=1)
    assert h.state[0] == HIT and h.lower[0] == h.upper[0] == 2.0**-22


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_pending_competitor_under_short_budget():
    # Zero initial direction selects vertex zero in both pieces. The first
    # certificate is tight, while the second block needs another iteration.
    a = Compound([box()], 1)
    first = box(center=(-2.5, 0, 0))
    order = np.arange(8)
    order[:2] = [1, 0]
    b = Compound([Piece(first.vertices[order], order[first.triangles], (), ()), box(center=(2.25, 0, 0))], 1)
    ix = np.zeros((2, 2), "i")
    q = np.zeros((2, 4), "f")
    q[:, 3] = [0.3, 0.55]
    raw = clearance(a, b, ix, q, steps=1)
    assert list(raw.state) == [UNKNOWN, HIT]
    assert (raw.blocks[:, 1] == 0).all() and not raw.converged.any() and raw.ambiguous.all()
    assert (raw.pending <= 0.25).all() and (raw.upper >= 0.5).all()
    h = clearance(a, b, ix, q, steps=1, exact_budget=2)
    assert (h.state == HIT).all() and h.converged.all()
    assert (h.blocks[:, 1] == 1).all() and (h.upper == 0.25).all()
