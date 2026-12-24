import numpy as np
import pytest
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.directional import directional
from taichi_forge.geometry._differential.normal_load import normal_map

from benchmarks.geometry_convex_pairs import identity_maps
from benchmarks.geometry_directional import pad, ramp
from tests import test_utils
from tests.python.geometry.test_geometry_convex_pairs import ARCHS, box


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_layer_and_corner_adjoint():
    a = Compound([box(), box(center=(0, 0, 5))], 1)
    b = Compound([box(center=(0, 0, 2)), box(center=(0, 0, 7))], 1)
    r = directional(a, b, [0, 0, 1], margin=1)
    m = normal_map(r, [2, 3, 4], instances=(6, 11))
    assert m.columns.shape[0] == 6
    assert set(zip(m.a.block, m.b.block)) == {(0, 0), (1, 1)}
    j = np.zeros(len(m.vertex))
    # All coincident columns share one amount. No replication per incident face.
    chosen = (m.a.block == 0) & (m.a.world[:, 0] == -1) & (m.a.world[:, 1] == -1)
    assert chosen.sum() > 1
    j[chosen] = 1 / chosen.sum()
    fa, fb = m.apply(j)
    for side, loads, instance, sign in [(m.a, fa, 6, -1), (m.b, fb, 11, 1)]:
        for (inst, k, t), v in loads.items():
            assert inst == instance
            if k:
                assert not v.any()
        np.testing.assert_allclose(sum(v.sum(0) for v in loads.values()), [0, 0, sign])
        rng = np.random.default_rng(714)
        velocity = {key: rng.standard_normal((3, 3)) for key in loads}
        work = sum(np.sum(velocity[key] * f) for key, f in loads.items())
        assert work == pytest.approx(sign * j @ (side.gather(velocity) @ m.direction))
    assert normal_map(r, [0, 0, 0], capacity=1).status == "capacity"
    empty = normal_map(directional(a, b, [0, 0, 1], budget=0), [0, 0, 0])
    assert empty.status == "budget" and empty.columns.shape == (6, 0)
    with pytest.raises(ValueError):
        empty.apply([])
    with pytest.raises(ValueError):
        m.apply(-j)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_bounds_with_pose_swap_units_and_triangulation():
    pytest.importorskip("scipy")
    from benchmarks.geometry_normal_load import backcheck, solve

    for flip in [False, True]:
        parts = [pad(-900, -128), pad(128, 900)]
        b = ramp()
        if flip:
            for p in parts + [b]:
                p.vertices[:4] = np.roll(p.vertices[:4], 1, axis=0)
                p.vertices[4:] = np.roll(p.vertices[4:], 1, axis=0)
        for scale in (1.0, 1.0e-6):
            pose = identity_maps(1)
            R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
            s = float(np.float32(scale))
            pose[0, :, :3] = s * R
            pose[0, :, 3] = np.array([31, -23, 108]) * s
            center = pose[0, :, 3].astype(float)
            ref = center + s * np.array([11.0, 23.0, 39.0])
            a, c = Compound(parts, 1, pose), Compound([b], 1, pose)
            for sign in (1, -1):
                n = sign * R[:, 2]
                r = directional(a, c, n) if sign == 1 else directional(c, a, n)
                m = normal_map(r, ref)
                side = m.a if sign == 1 else m.b
                x = (side.world - center) @ R[:, 0] / s
                assert min(abs(x)) >= 127.999999
                tau = np.cross(center - ref, n)
                hit = solve([m], [1], tau, s * 1024, [abs(x) / 256])
                assert hit.status == "feasible"
                np.testing.assert_allclose(hit.bounds, [0.5, 1.5], rtol=0, atol=2.0e-12)
                for w in hit.extremes:
                    backcheck([m], w, [1], tau, s * 1024)
                for x0 in (256.0, 257.0):
                    t = np.cross(center - ref + s * x0 * R[:, 0], n)
                    out = solve([m], [1], t, s * 1024)
                    assert out.status == ("feasible" if x0 == 256 else "separated")
                    if x0 > 256:
                        assert out.gap / s == pytest.approx(1)
    # These are distinct measures with the same six rigid test responses.
    for x in (64, 192, 224):
        p = np.array([[x, 0, 0], [-x, 0, 0]])
        np.testing.assert_array_equal(np.cross(p, [0, 0, 1]).mean(0), 0)
        assert abs(p[:, 0]).mean() / 256 == x / 256


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_group_constraints_and_unknown():
    pytest.importorskip("scipy")
    from benchmarks.geometry_normal_load import backcheck, classify, solve

    a = Compound([box()], 1)
    maps = []
    for n in np.eye(3, dtype=int)[:2]:
        b = Compound([box(center=n * 2)], 1)
        maps.append(normal_map(directional(a, b, n), [0, 0, 0]))
    target = np.array([0.0, 0.0, 1.5])
    # Group 0 alone cannot deliver z=1.5. With a second direction and
    # both group totals fixed the combined target is attainable.
    assert solve(maps[:1], [1], target, 1).status == "separated"
    result = solve(maps, [1, 1], target, 1)
    assert result.status == "feasible"
    backcheck(maps, result.amounts, [1, 1], target, 1)
    assert solve(maps, [1, 0.25], target, 1).status == "separated"
    nested = directional(a, Compound([box((0.5, 0.5, 0.5))], 1), [0, 0, 1])
    inner = normal_map(nested, [0, 0, 0])
    outer = normal_map(nested, [0, 0, 0], outer=True)
    assert not len(inner.vertex) and outer.uncertain.all()
    assert classify(solve([inner], [1], [0, 0, 0], 1), solve([outer], [1], [0, 0, 0], 1)) == "unknown"
