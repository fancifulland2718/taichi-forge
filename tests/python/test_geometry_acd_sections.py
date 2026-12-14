"""Check the delivered hulls independently of cut discovery and winding certificates."""

from collections import Counter
from itertools import combinations

import numpy as np
from taichi_forge.geometry._core import homogeneous as exact
import pytest
from taichi_forge.geometry._processing import acd as _acd
from taichi_forge.geometry._processing import acd_sections as _acd_sections

from benchmarks.geometry_acd_sections import (
    build,
    candidates,
    exterior,
    jaw,
    sleeve,
    throat,
    witnesses,
)


def volume(tri):
    a, b, c = tri.astype(float).transpose(1, 0, 2)
    return np.sum(a * np.cross(b, c)) / 6


def audit(x, t, r):
    assert r.status == "accepted", r.reason
    assert sorted(i for p in r.pieces for i in p.source_faces) == list(range(len(t)))
    for i, p in enumerate(r.pieces):
        assert not p.vertices.flags.writeable and not p.triangles.flags.writeable
        assert p.vertices.dtype == np.float32
        assert volume(p.vertices[p.triangles]) > 0
        for j, cycle in p.interfaces:
            assert (i, (cycle[0],) + cycle[:0:-1]) in r.pieces[j].interfaces
            common = set(map(tuple, p.vertices)) & set(map(tuple, r.pieces[j].vertices))
            assert len(common) == len(cycle)
    # With no interior caps the entire outer surface must still close.
    tri = exterior(r.pieces)
    cnt = Counter((tuple(a), tuple(b)) for row in tri for a, b in zip(row, np.roll(row, -1, axis=0)))
    assert all(n == cnt[b, a] == 1 for (a, b), n in cnt.items())
    assert volume(tri) == pytest.approx(sum(volume(p.vertices[p.triangles]) for p in r.pieces), rel=1.0e-12)
    return tri


def test_bore_clearance():
    x, t = sleeve()
    r = build(x, t)
    tri = audit(x, t, r)
    assert (r.planned, r.nodes, len(r.pieces)) == (64, 32, 32)
    assert max(p.error_bound for p in r.pieces) <= 35.0e-6
    assert 0.00498 < throat(tri) < 0.00499
    assert 0.00499999 < throat(x[t]) < 0.00500001
    assert throat(tri, 40e-6) < 0.00495 < throat(x[t], 40e-6)
    assert throat(tri, 0.0, 0.015) < 0.00495 < throat(x[t], 0.0, 0.015)
    # Independent material test using oriented face normals.
    hit = np.zeros(16, dtype=bool)
    for p in r.pieces:
        a, b, c = p.vertices.astype(float)[p.triangles].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        hit |= (np.einsum("ijk,jk->ij", witnesses()[:, None] - a, n) <= 1.0e-14).all(1)
    assert hit.all()
    assert max(np.linalg.norm(a + b) * 0.5 for a, b in combinations(witnesses(), 2)) < 0.00495


def test_reindexed_and_retriangulated():
    x, t = sleeve(flip=True)
    rng = np.random.default_rng(17)
    order = rng.permutation(len(x))
    faces = np.argsort(order)[rng.permutation(t)]
    a = build(x, t)
    b = build(x[order], faces)
    assert a.pieces and b.pieces
    assert [p.vertices.tobytes() for p in a.pieces] == [p.vertices.tobytes() for p in b.pieces]


@pytest.mark.parametrize(
    "n,flip,mouth,web",
    [(1, False, 2.0, 0.04), (1, True, 0.02, 0.4), (16, True, 2.0, 0.4)],
)
def test_two_notches(n, flip, mouth, web):
    x, t = jaw(n, flip, mouth, web)
    x = 2 * x[:, [2, 0, 1]] + np.array([0.015, -0.01, 0.03], np.float32)
    r = build(x, t, pieces=10)
    tri = audit(x, t, r)
    assert len(r.pieces) == 10
    assert volume(tri) == pytest.approx(volume(x[t]), rel=2.0e-6)
    assert max(p.error_bound for p in r.pieces) < 1.0e-8


def test_abstention_and_exact_recovery():
    x, t = sleeve()
    for args in [dict(pieces=16), dict(error=20.0e-6), dict(nodes=1)]:
        r = build(x, t, **args)
        assert r.status == "inconclusive" and not r.pieces and r.reason
    assert build(x, t[:-1]).status == "rejected"
    assert build(x, t[:, ::-1]).status == "rejected"
    # A locally valid stored hull is not a certificate for the compound.
    pts = [exact._lift(x[i * 64 + j]) for i in range(5) for j in (16, 17, 18)]
    cell, _ = _acd_sections._local_hull(pts)
    assert all(exact._dot(q, p) <= 0 for p in cell for q in pts)
    assert _acd._six_volume(cell.values()) > 0


def test_seam_and_opposing_walls():
    assert list(candidates()) == [(-20, 0, 69), (-20, 50, 131), (0, 0, 1), (0, 50, 111)]

    # Project onto each finite box and check the supporting inequality in
    # every incident box, including a neighbor with an inactive projection.
    # Integer coordinates in micrometres, outside centers only.
    def minima(boxes, center, radius):
        local = set()
        for lo, hi in boxes:
            q = np.clip(center, lo, hi)
            n = center - q
            if n @ n > radius**2:
                continue
            for a, b in boxes:
                if np.all(q >= a) and np.all(q <= b):
                    support = np.where(n > 0, b, a)
                    if n @ (support - q) > 0:
                        break
            else:
                local.add(tuple(q))
        return sorted(np.linalg.norm(center - q) - radius for q in local)

    flat = [([-2000, -2000, -1000], [2000, 2000, 0])]
    seam = [([-2000, -2000, -1000], [0, 2000, 0]), ([0, -2000, -1000], [2000, 2000, 0])]
    for x in range(-400, 401, 5):
        c = np.array([x, 0, 730])
        assert minima(flat, c, 750) == minima(seam, c, 750) == [-20]
    channel = [
        ([-2000, 0, -2000], [-1000, 20000, 2000]),
        ([1000, 0, -2000], [2000, 20000, 2000]),
        ([-2000, -1000, -2000], [2000, 0, 2000]),
    ]
    assert minima(channel, np.array([20, 10000, 0]), 1050) == [-70, -30]


def test_finer_sections_restore_eccentric_passage():
    x, t = sleeve()
    r = build(x, t, pieces=64, error=1.0e-6)
    tri = audit(x, t, r)
    assert len(r.pieces) == 64 and max(p.error_bound for p in r.pieces) < 1.0e-6
    for offset, slope in [(40.0e-6, 0), (0, 0.015)]:
        assert throat(tri, offset, slope) > 0.00495
        assert abs(throat(tri, offset, slope) - throat(x[t], offset, slope)) < 1.0e-6


def test_unsupported_oblique_seam():
    x, t = sleeve()
    c, s = np.cos(0.19), np.sin(0.19)
    y = (x @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])).astype(np.float32)
    r = build(y, t)
    assert r.status == "inconclusive" and not r.pieces
