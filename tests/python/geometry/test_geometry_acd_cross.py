"""Check virtual cuts independently against stored faces, then check the packed solids."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from taichi_forge.geometry._core.homogeneous import _Unresolved
from taichi_forge.geometry._processing.acd_cross import Limits, _verify

from benchmarks.geometry_acd_cross import (
    SHIFTS,
    build,
    key,
    prepare,
    refine,
    seat,
    shifted,
)
from benchmarks.geometry_acd_fit import choose, fit_case, uniform, workspace
from benchmarks.geometry_acd_sections import exterior, jaw, sleeve
from benchmarks.geometry_acd_sweeps import check


def boundary(rows):
    e = Counter((a, b) for tri in rows for a, b in zip(tri, tri[1:] + tri[:1]))
    return e - Counter({(b, a): n for (a, b), n in e.items()})


def area(weights):
    # Independent exact area ratio in original triangle coordinates.
    def uv(p):
        return Fraction(p[1], sum(p)), Fraction(p[2], sum(p))

    q = [uv(w) for w in weights]
    return sum(x * v - y * u for (x, y), (u, v) in zip(q, q[1:] + q[:1]))


def audit(b, result):
    pieces = result.pieces
    patches = [f for p in pieces for f in p.fragments]
    assert Counter(patches) == Counter(b.fragments)
    assert sorted(j for p in pieces for j in p.construction_faces) == list(range(len(b.triangles)))
    masses = Counter()
    for f in patches:
        assert all(min(w) >= 0 for w in f.weights)
        ratio = area(f.weights)
        assert ratio > 0
        masses[f.source] += ratio
    assert masses == Counter(range(len(b.source_indices)))
    assert len(set(f.source for f in patches)) < sum(len(p.source_faces) for p in pieces)
    for i, p in enumerate(pieces):
        assert set(p.source_faces) == {f.source for f in p.fragments}
        assert p.error_bound <= 35e-6
        for j, loop in p.interfaces:
            assert (i, (loop[0],) + loop[:0:-1]) in pieces[j].interfaces
    # Artificial interfaces disappear from the exterior. The outer shell
    # must still close by matching packed positions, without an epsilon.
    rows = [tuple(map(tuple, q)) for q in exterior(pieces)]
    assert not boundary(rows)


@pytest.mark.parametrize("pair", SHIFTS)
def test_shifted_caps(pair):
    x, t = shifted(*pair)
    ref, faces = sleeve()
    assert np.array_equal(x, ref)
    for i, sign in [(1, 1), (4, -1)]:
        ids = slice(128 * i, 128 * (i + 1))
        assert boundary(t[ids].tolist()) == boundary(faces[ids].tolist())
        assert np.ptp(x[t[ids], 2]) == 0
        for a, b, c in x[t[ids], :2]:
            u, v, w = ([Fraction(float(z)) for z in row] for row in (a, b, c))
            assert sign * ((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])) > 0
    original = workspace(x, t)
    assert len(original.order) == 1
    b = prepare(x, t)
    assert len(b.order) == 64
    assert choose(b, fit_case(48), 32).status == "infeasible"
    for offset, limit, guard in [(40, 32, 3e-6), (48, 64, 1e-6)]:
        spec = fit_case(offset)
        assert choose(original, spec, limit).status == "inconclusive"
        r = choose(b, spec, limit, policy="move")
        assert r.status == "accepted"
        assert len(r.result.pieces) == limit
        assert check(r.result.pieces, spec, guard).passed
        audit(b, r.result)


def test_local_refinement_and_renumbering():
    x, t = shifted()
    dense = refine(x, t)
    rng = np.random.default_rng(19)
    order = rng.permutation(len(x))
    permuted = (x[order], np.argsort(order)[rng.permutation(t)])
    expected = key(build(x, t, fit_case(), 32).result.pieces)
    for v, f in (dense, permuted, shifted(flip=True)):
        b = prepare(v, f)
        assert np.array_equal(b.source_indices, f)
        result = choose(b, fit_case(), 32, policy="move").result
        assert key(result.pieces) == expected
        audit(b, result)


def test_bad_overlay_and_tight_limits():
    x, t = shifted()
    b = prepare(x, t)
    fr = b.fragments
    i = next(k for k, q in enumerate(fr) if len(q.weights) > 3)
    for broken in (
        fr[:i] + fr[i + 1 :],
        fr + (fr[i],),
        fr[:i] + (replace(fr[i], weights=fr[i].weights[::-1]),) + fr[i + 1 :],
    ):
        with pytest.raises(_Unresolved):
            b.verify(broken)
    # An invented triangle inside the aperture has the same supporting
    # plane and winding as the top cap, but no material at its center.
    target = list(b._layout.triangles)
    j = next(q.face for q in fr if 128 <= q.source < 256)
    target[j] = (128, 144, 160)
    with pytest.raises(_Unresolved):
        _verify(b._layout.points, list(map(tuple, t.tolist())), target, fr)
    for limits in (Limits(max_vertices=120), Limits(candidates=100), Limits(fragments=700)):
        r = build(x, t, fit_case(), 32, limits=limits)
        assert r.status == "inconclusive" and r.result is None and "budget" in r.reason
    assert build(x, t[:-1], fit_case(), 32).status == "rejected"


def test_do_not_flatten_or_infer_impossibility():
    x, t = shifted()
    v, f = refine(x, t, step=True)
    assert build(v, f, fit_case(), 32).status == "inconclusive"
    c, s = np.cos(0.19), np.sin(0.19)
    tilted = (x @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])).astype(np.float32)
    assert build(tilted, t, fit_case(), 32).status == "inconclusive"
    # Existing exact-edge grouping remains available on a branching proposal.
    assert len(uniform(workspace(*jaw(16, True)), 10).pieces) == 10


@pytest.mark.parametrize("args", [(1, 8, False), (2, 12, True), (3, 9, False)])
def test_unequal_boundaries(args):
    x, t, spec = seat(*args)
    assert len(workspace(x, t).order) == 1
    b = prepare(x, t)
    assert len(b.order) == 72
    r = choose(b, spec, 36, policy="move")
    assert check(r.result.pieces, spec, guard=3.8e-6).passed
    audit(b, r.result)


def test_four_point_face_interiors():
    from benchmarks.geometry_acd_cross_projection import diagnostics, reference, sample

    x, t, spec = seat()
    result = build(x, t, spec, 36).result
    coords, _, _ = sample()
    assert any(set(map(tuple, coords)) <= set(map(tuple, p.vertices)) for p in result.pieces)
    assert reference() < -1.0e-6
    assert diagnostics() > 1.0e-6


def test_pullback_after_changing_only_source_connectivity():
    # Render the same affine data on two different source triangulations.
    # A geometry-only cache would incorrectly reuse all 640 source IDs.
    mappings = []
    outputs = []
    for pair in ((3, 2), (5, -3)):
        x, t = shifted(*pair)
        b = prepare(x, t)
        r = choose(b, fit_case(), 32, policy="move").result
        rows = [f for p in r.pieces for f in p.fragments]
        b.verify(rows)
        outputs.append(key(r.pieces))
        mappings.append({(f.source, f.face) for f in rows})
        attr = x.astype(float) @ np.array([3.0, -2.0, 7.0])
        for f in rows:
            w = np.mean([[u / sum(point) for u in point] for point in f.weights], axis=0)
            src = t[f.source]
            target = b.triangles[f.face]
            xyz = b.positions[target]
            p = w @ b.positions[src]
            uv = np.linalg.lstsq((xyz[1:] - xyz[0]).T, p - xyz[0], rcond=None)[0]
            v = np.r_[1.0 - sum(uv), uv]
            assert min(v) >= -1.0e-12
            assert abs(w @ attr[src] - v @ attr[target]) < 1.0e-14
    assert outputs[0] == outputs[1] and mappings[0] != mappings[1]
