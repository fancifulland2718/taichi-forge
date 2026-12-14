"""Independent stored-point checks for the opt-in prism construction."""

from collections import Counter
from itertools import combinations

import numpy as np
from taichi_forge.geometry._core import homogeneous as exact
import pytest
import taichi_forge as ti

from benchmarks.geometry_acd_extrusion import ANGLES, alternate_cap, build, candidates, irregular, rotated, rotation
from benchmarks.geometry_convex_partition import fixture, host_distance, sweep, windows
from taichi_forge.geometry._processing import acd_extrusion as ex


def turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def edges(poly):
    return zip(poly, poly[1:] + poly[:1])


def chain(rings, points):
    # Independent quadratic subdivision, without grouping by a line key.
    spans = Counter()
    for ring in rings:
        for a, b in edges(ring):
            inside = sorted(p for p in points if min(a, b) <= p <= max(a, b) and turn(a, b, p) == 0)
            sign = 1 if a < b else -1
            for u, v in zip(inside, inside[1:]):
                spans[u, v] += sign
    return {e: n for e, n in spans.items() if n}


def validate(x, t, result):
    assert result.status == "accepted", result.reason
    axis = result.pieces[0].axis
    order = [(axis + i) % 3 for i in (1, 2, 0)]
    ratios = [[float(q).as_integer_ratio() for q in row] for row in x[:, order]]
    den = max(d for row in ratios for _, d in row)
    points = [tuple(n * (den // d) for n, d in row) for row in ratios]
    ids = {tuple(p): i for i, p in enumerate(x)}

    def volume(tris):
        return sum(
            (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
            )
            for a, b, c in tris
        )

    source = [[points[i] for i in row] for row in t]
    xy = {p[:2] for p in points}
    high = max(p[2] for p in points)
    target = [tuple(p[:2] for p in tri) for tri in source if all(p[2] == high for p in tri)]
    rings = []
    total = 0
    for i, p in enumerate(result.pieces):
        assert p.axis == axis and not p.cuts and p.vertices.dtype == np.float32
        assert set(p.source_faces) == {f for f, _ in p.patches}
        assert np.all(x[list(p.lower), axis] < x[list(p.upper), axis])
        ring = tuple(points[k][:2] for k in p.lower)
        assert ring == tuple(points[k][:2] for k in p.upper)
        assert all(turn(a, b, q) > 0 for a, b in edges(ring) for q in ring if q not in (a, b))
        rings.append(ring)
        packed = [ids[tuple(v)] for v in p.vertices]
        assert set(packed) == set(p.lower + p.upper)
        tri = ti.geometry.SurfaceTopology(len(packed), p.triangles)
        assert tri.diagnostics.components[0].volume_applicable
        value = volume([[points[packed[k]] for k in row] for row in p.triangles])
        assert value > 0
        total += value
        for peer, a, b in p.interfaces:
            assert (i, b, a) in result.pieces[peer].interfaces
    assert total == volume(source)
    assert chain(rings, xy) == chain(target, xy)
    assert set.union(*(set(p.source_faces) for p in result.pieces)) == set(range(len(t)))
    for a, b in combinations(rings, 2):
        # A separating edge is sufficient for convex polygons.
        assert any(max(turn(u, v, q) for q in other) <= 0 for ring, other in ((a, b), (b, a)) for u, v in edges(ring))


@pytest.mark.parametrize("angle", ANGLES)
def test_skew_stored_f32(angle):
    x, t = rotated(angle)
    r = build(x, t)
    validate(x, t, r)
    assert len(r.pieces) == 4
    assert {tuple(q) for p in r.pieces for q in p.vertices} == set(map(tuple, x))
    assert host_distance(r.pieces, np.zeros((1, 3)))[0] == pytest.approx(0.00093632918, abs=2e-10)
    if angle in (0, 35, "r"):
        for q, ref in sweep("skew"):
            measured = host_distance(r.pieces, (q @ rotation(angle)).astype("f").astype(float))
            np.testing.assert_allclose(measured, ref, rtol=0, atol=1e-8)
    if angle == "r":
        old = build(x, t, "cost")
        assert not old.pieces and "nonplanar f32" in old.reason


def test_cap_diagonals_axis_and_permutation():
    rng = np.random.default_rng(163)
    x, t = alternate_cap(*rotated(35))
    for k in range(3):
        order = rng.permutation(len(x))
        v = np.roll(x * [1.25, 0.75, 1.5], k, axis=1).astype("f")[order]
        f = np.argsort(order)[np.roll(rng.permutation(t), k, axis=1)]
        result = build(v, f)
        validate(v, f, result)
        assert len(result.pieces) == 4
    r = build(x, t, "prism-triangles", 8)
    validate(x, t, r)
    assert len(r.pieces) == 8
    # At least one source face on the other cap was actually split.
    assert max(Counter(i for p in r.pieces for i in p.source_faces).values()) > 1


@pytest.mark.parametrize("mesh", [fixture("slot"), windows(2), windows(4), irregular()])
def test_other_profiles(mesh):
    x, t = mesh
    x = x.astype("f")
    r = build(x, t, limit=12)
    validate(x, t, r)
    assert len(r.pieces) < len(t) // 4


def test_prism_refuses_warp_taper_loss_and_three_piece_hole():
    x, t = rotated(0, "hole")
    assert build(x, t, limit=3).status == "inconclusive"
    y = x.copy()
    y[8, 2] = np.nextafter(y[8, 2], np.float32(np.inf))
    z = x.copy()
    z[12:, :2] *= 0.75
    for v in [y, z, fixture("hole")[0]]:
        r = build(v, t)
        assert r.status == "inconclusive" and not r.pieces
    assert build(x, t[:-1]).status == "rejected"


def test_t_junction_and_equal_area_corruption():
    a = ((0, 0), (1, 0), (1, 2), (0, 2))
    b = ((1, 0), (2, 0), (2, 1), (1, 1))
    c = ((1, 1), (2, 1), (2, 2), (1, 2))
    boundary = set(edges(((0, 0), (2, 0), (2, 2), (0, 2))))
    adj = ex._interfaces([a, b, c], boundary)
    assert len(adj[0]) == 2
    with pytest.raises(exact._Unresolved):
        ex._interfaces([a, b, b], boundary)


def test_duplicate_and_oblique_sphere_candidates():
    result = build(*rotated(0))
    gap = candidates(result.pieces)
    assert np.allclose(gap.min(1), -20.0e-6, rtol=0, atol=1.0e-9)
    assert np.count_nonzero(gap[80] <= 0) == 2
    assert np.count_nonzero(gap[100] <= 0) == 2
    secondary = np.sort(gap[100])[1]
    assert secondary == pytest.approx(np.hypot(0.00073, 0.0001) - 0.00075, abs=1.0e-9)


def test_retry_orders_and_partial_interfaces():
    v, t = windows(4)
    r = build(v.astype("f"), t, limit=7)
    validate(v.astype("f"), t, r)
    assert len(r.pieces) == 7
    assert any(a not in p.lower or b not in p.lower for p in r.pieces for _, a, b in p.interfaces)


def test_shared_section_matches_oblique_profile_with_reflection():
    x, t = irregular()
    v = (x @ rotation(23))[:, [1, 0, 2]].astype("f")
    u = t[:, ::-1].copy()
    result = build(v, u, limit=5)
    validate(v, u, result)
