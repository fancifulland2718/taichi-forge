import numpy as np
import pytest
from taichi_forge.geometry._processing.simplify import Simplifier, audit

from benchmarks.geometry_simplify import check_pin, flange, plate, properties
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_clearance_is_not_a_topology_test():
    x, t = plate()
    r = Simplifier(x, t).build(32)
    proxy = r.mesh.x, r.mesh.t
    assert r.status == "exact" and 32 < len(proxy[1]) < len(t)
    assert np.array_equal(x[r.vertex_ids], r.mesh.x)
    assert audit(x, t, *proxy) == "exact"
    bad = plate(8, False)
    assert audit(x, t, *bad) == "coverage"
    a = check_pin(x, t)
    h = check_pin(*proxy)
    b = check_pin(*bad)
    assert a["state"] == h["state"] == [0, 1, 1, 0, 0]
    assert b["state"] == [1, 1, 1, 1, 0]
    assert a["gaps"][0] == pytest.approx(np.cos(np.pi / 16) - 0.95, abs=5e-8)
    assert b["gaps"][0] == pytest.approx(np.cos(np.pi / 8) - 0.95, abs=5e-8)
    for old, new in zip(properties(x, t), properties(*proxy)):
        np.testing.assert_allclose(old, new, atol=1.0e-11, rtol=1.0e-13)


def test_resolve_inside_a_new_triangle_and_across_a_seam():
    x, t = plate()
    materials = np.zeros(len(t), "i")
    materials[0] = 1
    b = Simplifier(x, t, materials=materials, protected=[64, 65])
    r = b.build(80)
    assert r.status == "exact" and {64, 65, *t[0]} <= set(r.vertex_ids)
    assert (
        audit(
            x,
            t,
            r.mesh.x,
            r.mesh.t,
            materials=materials,
            candidate_materials=r.mesh.materials,
        )
        == "exact"
    )
    assert audit(x, t, r.mesh.x, r.mesh.t, materials=materials) == "coverage"
    assert r.resolve(0, [1, 0, 0], budget=0) is None
    assert len(r.resolve(0, [1, 0, 0])) > 1
    crossed = False
    for i, tri in enumerate(r.mesh.t):
        origins = set()
        for w in np.eye(3) * 0.625 + 0.125:
            hits = r.resolve(i, w)
            assert hits
            for f, weights in hits:
                np.testing.assert_allclose(
                    w @ r.mesh.x[tri], weights @ x[t[f]], atol=1.0e-12, rtol=0
                )
                assert r.source_regions[f] == r.trial_regions[i]
                origins.add(f)
        crossed |= len(origins) > 1
    assert crossed


def test_rejected_trial_cache_and_budget():
    x, t = flange()
    b = Simplifier(x, t)
    trial = b.build(240, mode="quadric")
    assert len(trial.trial.t) < len(t)
    assert trial.status == "coverage" and trial.mesh is trial.source
    assert np.array_equal(trial.vertex_ids, np.arange(len(x)))
    assert trial.regions is trial.source_regions
    assert np.array_equal(x[trial.trial_vertex_ids], trial.trial.x)
    assert b.build(240, mode="quadric") is trial
    assert b.build(240, mode="quadric", budget=0).status == "budget"
    assert b.build(240).status == "unchanged"
    a, c = plate()
    saved = a.copy()
    builder = Simplifier(a, c)
    out = builder.build(128)
    a[:, 0] *= 2
    assert builder.build(128) is out and np.array_equal(out.source.x, saved)
    assert not np.array_equal(Simplifier(a, c).source.x, saved)
    assert np.array_equal(Simplifier(saved, c).build(128).mesh.t, out.mesh.t)
    assert builder.build(100, budget=1).mesh is builder.source


def test_refuse_open_flipped_self_intersecting_or_coincident_input():
    x, t = plate(refine=False)
    for invalid in (t[1:], np.vstack([t[0, ::-1], t[1:]]), np.vstack([t, t[:1]])):
        with pytest.raises(ValueError):
            Simplifier(x, invalid)
    p = x.copy()
    p[0] = p[1]
    with pytest.raises(ValueError):
        Simplifier(p, t)
    p = x.copy()
    p[0, 2] = 3
    with pytest.raises(ValueError, match="self-intersection"):
        Simplifier(p, t)
    with pytest.raises(ValueError):
        Simplifier(np.vstack([x, x]), np.vstack([t, t + len(x)]))
