from dataclasses import replace

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.compound import UNKNOWN
from taichi_forge.geometry._collision.solid import Solid
from taichi_forge.geometry._collision.solid_screen import (
    CertifiedSections,
    Screen,
    _amplification,
    _screen,
)
from taichi_forge.geometry._core.capabilities import has_f64

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_acd_fit import choose, fit_case
from tests import test_utils


def probes():
    centers = np.array([[4.9, 0, 0], [4.91 * np.cos(np.pi / 32), 4.91 * np.sin(np.pi / 32), 0]])
    return (np.column_stack((centers, [0.1, 0.1], [0.0, 0.0])) * 0.001).astype("f")


def test_units_and_directions():
    q = np.array([[0, 0, 0, 0.75, 0.25]] * 3, "f")
    v = np.array([0.6, 1.25, 1.5]) ** 2
    np.testing.assert_array_equal(_screen(q, v, v, 0.25, 0.1), [1, UNKNOWN, 0])
    np.testing.assert_array_equal(_screen(q, v, v, 0.1, 0.5), [UNKNOWN, 0, 0])
    assert _amplification(np.diag([0.5, 2.0, 1.0])) == 2.0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_two_sided_and_stale():
    if not has_f64():
        pytest.skip("solid certificates require native f64")
    x, t = shifted()
    b = CertifiedSections(ti.geometry.SurfaceTopology(len(x), t), x, max_error=35.0e-6)
    r = choose(b, fit_case(40), 32, policy="move").result
    q = probes()
    asset = Solid(x, t)
    u = asset.place()
    plan = b.bind(u, r, 2)
    proxy, key = plan.measure(q)
    h = u.nearest(q)
    np.testing.assert_array_equal(proxy.state, [1, 0])
    np.testing.assert_array_equal(h.state, [0, 1])
    for hit, expected in ((proxy, [-6.771814, 6.871131]), (h, [5.902428, -4.085601])):
        gap = (np.linalg.norm(q[:, :3] - hit.point, axis=1) - q[:, 3]) * 1e6
        np.testing.assert_allclose(gap, expected, rtol=0, atol=1e-5)
    proxy.upper2[:] = 0.0
    for local in (False, True):
        unknown = plan.classify(q, reuse=key, local=local, review_budget=0)
        assert unknown.used_proxy and np.all(unknown.state == UNKNOWN)
        partial = plan.classify(q, reuse=key, local=local, review_budget=1)
        np.testing.assert_array_equal(partial.state, [0, UNKNOWN])
        z = plan.classify(q, reuse=key, local=local)
        np.testing.assert_array_equal(z.state, [0, 1])
    q2 = q[::-1].copy()
    switched = plan.classify(q2, reuse=key)
    assert not switched.used_proxy and switched.reviewed.all()
    np.testing.assert_array_equal(switched.state, [1, 0])
    _, next_key = plan.measure(q2)
    assert not plan.classify(q, reuse=key).used_proxy
    assert not plan.classify(q, reuse=next_key).used_proxy
    assert not plan.classify(np.tile(q, (2, 1))).used_proxy
    # Anisotropic scale and new placement. An old token is never valid here.
    pose = np.array([[0, -1.5, 0, 0.5], [1.5, 0, 0, 0.25], [0, 0, 0.5, 0]], "f")
    moved = asset.place(pose)
    world = q.copy()
    world[:, :3] = q[:, :3].astype(float) @ pose[:, :3].T + pose[:, 3]
    world[:, 3] *= 1.5
    current = b.bind(moved, r, 2)
    assert not current.classify(world, reuse=key).used_proxy
    np.testing.assert_array_equal(current.classify(world).state, moved.classify(world).state)
    for invalid in [Screen(u), b.bind(u, replace(r), 2), b.bind(Solid(x, t[::-1]).place(), r, 2)]:
        assert not invalid.classify(q).used_proxy
        np.testing.assert_array_equal(invalid.classify(q).state, [0, 1])
    r.pieces[0].vertices[0, 0] += 1.0e-6
    assert not b.bind(u, r, 2).classify(q).used_proxy
    assert plan.classify(q).used_proxy


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_original_center_or_proxy_point():
    if not has_f64():
        pytest.skip("solid certificates require native f64")
    from taichi_forge.geometry._collision.compound import Compound

    from benchmarks.geometry_acd_cross_projection import sample
    from benchmarks.geometry_compound import guide

    parts, _, x, t = guide("seat")
    _, center, radius = sample()
    rows = np.array([[*center, radius, 0]], "f")
    proxy = Compound(parts, 1).nearest(rows)
    u = Solid(x, t, face_order=np.arange(len(t))[::-1]).place()
    source = u.nearest(rows)
    picked = u.nearest(np.array([[*proxy.point[0], 0.0, 0.0]], "f"))
    assert proxy.state[0] == 1 and source.state[0] == 0
    assert source.face[0] == 383 and picked.face[0] == 385
    assert source.normal_valid[0] and not source.ambiguous[0]
    assert abs((np.linalg.norm(source.point[0] - center) - radius) * 1e6 - 10.476011) < 1.0e-5
    np.testing.assert_allclose(source.weights[0], [0.09920985, 0.52736889, 0.37342125], atol=1.0e-8)
