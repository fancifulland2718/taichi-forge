"""Assembly constraints are checked on the emitted solids, outside the planner."""

from dataclasses import replace

import numpy as np
import pytest
from taichi_forge.geometry._processing.acd import Piece

from benchmarks.geometry_acd_fit import (
    Requirements,
    Sweep,
    build_proxy,
    choose,
    fit_case,
    guide,
    uniform,
    workspace,
)
from benchmarks.geometry_acd_sections import exterior, sleeve, throat
from benchmarks.geometry_acd_sweeps import check, lower_bound


def test_disk_stop_and_tilt_are_independent():
    b = workspace(*sleeve())
    a = fit_case()
    original = uniform(b, 32)
    assert check(original.pieces, a).blocked == (0, 1)
    over = uniform(b, 32, 18.16e-6)
    v = check(over.pieces, a)
    assert not v.blocked and not v.lost
    assert v.missed == tuple(range(1, 65))
    narrow = uniform(b, 32, 14.2e-6)
    assert check(narrow.pieces, a).passed
    assert not check(narrow.pieces, a, guard=1e-6).passed
    picked = choose(b, a, 32)
    assert picked.status == "accepted"
    assert len(picked.result.pieces) == picked.bound == 32
    assert check(picked.result.pieces, a, guard=3e-6).passed
    assert max(p.error_bound for p in picked.result.pieces) <= 35e-6
    assert sorted(k for p in picked.result.pieces for k in p.source_faces) == list(range(640))
    # Full stroke radial minima computed again by f64 projection.
    tri = exterior(picked.result.pieces)
    assert throat(tri) > 0.004993
    assert throat(tri, slope=0.015) > 0.004953
    assert check(picked.result.pieces, fit_case(48)).blocked == (0,)


def test_count_proof_and_recovery():
    b = workspace(*sleeve())
    req = fit_case(48)
    assert len(lower_bound(req)) == 64
    assert len(lower_bound(replace(req, stops=req.stops[:1]))) == 1
    assert len(lower_bound(replace(req, clear=req.clear[1:]))) == 0
    fail = choose(b, req, 32)
    assert fail.status == "infeasible" and fail.result is None
    assert not fail.attempts and not b.cached_groups
    ok = choose(b, req, 64)
    assert len(ok.result.pieces) == 64
    assert check(ok.result.pieces, req, guard=1.0e-6).passed
    assert choose(b, req, 64, guard=2.0e-6).status == "inconclusive"
    assert b.cached_groups == 64


@pytest.mark.parametrize("flip,bulge,count", [(False, 0.04, 33), (True, 0.015, 34)])
def test_local_refinement_and_interface_reuse(flip, bulge, count):
    x, t, req = guide(flip, bulge)
    b = workspace(x, t)
    base = uniform(b, 32)
    assert not check(base.pieces, req).passed
    r = choose(b, req, 48, policy="split", span=2)
    assert len(r.result.pieces) == count
    assert check(r.result.pieces, req).passed
    expected = b.cached_groups
    same = choose(b, req, 48, policy="split", span=2)
    assert expected == b.cached_groups
    for p, q in zip(r.result.pieces, same.result.pieces):
        assert p.vertices is q.vertices
    moved = choose(b, req, 32, policy="move")
    assert len(moved.result.pieces) == 32 and check(moved.result.pieces, req).passed
    for i, p in enumerate(moved.result.pieces):
        for j, cycle in p.interfaces:
            other = moved.result.pieces[j]
            assert (i, (cycle[0],) + cycle[:0:-1]) in other.interfaces
            assert len(set(map(tuple, p.vertices)) & set(map(tuple, other.vertices))) == len(cycle)


def test_exact_boundary_and_axis_through_facet():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    body = (Piece(x, t, (), ()),)
    tangent = Sweep((-0.5, 0.25, 0.0), (0.0, 0.0, -3.0), 0.5)
    outside = replace(tangent, radius=np.nextafter(0.5, 0.0))
    through = Sweep((0.25, 0.25, 0.0), (0.0, 0.0, 0.25), 1e-12)
    result = check(
        body, Requirements((tangent, outside, through), (tangent, outside, through), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    )
    assert result.blocked == (0, 2)
    assert result.missed == (1,)
    assert result.lost == (1,)


def test_unsupported_does_not_prove_infeasible():
    x, t = sleeve()
    c, s = np.cos(0.19), np.sin(0.19)
    y = (x @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])).astype(np.float32)
    case = build_proxy(y, t, fit_case(), 32)
    assert case.status == "inconclusive" and case.result is None
    assert build_proxy(x, t[:-1], fit_case(), 32).status == "rejected"
    b = workspace(x, t)
    assert b.pack((b.order, b.order), x, max_nodes=32).status == "inconclusive"
