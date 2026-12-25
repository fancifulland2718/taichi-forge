from itertools import permutations
from pathlib import Path
from runpy import run_path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.integer import _ints, _triangle, _units
from taichi_forge.geometry._queries.triangle_feature import triangle_feature, triangle_witness
from taichi_forge.geometry.experimental import sliding

from tests import test_utils


demo = run_path(str(Path(ti.__file__).parent / "examples/features/closed_triangle.py"))
sample = demo["sample"]
sample_witness = demo["sample_witness"]
sample_displacement = demo["sample_displacement"]
displacement_jvp = demo["displacement_jvp"]
displacement_vjp = demo["displacement_vjp"]
material_frame = demo["material_frame"]
material_jvp = demo["material_jvp"]
material_vjp = demo["material_vjp"]
TRI = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)


def reference_projection(p, tri):
    # Keep the projection and gap in integer units until the final division.
    # Rounded barycentric weights can leave a spurious gap on a shared edge.
    data = np.vstack((p, tri))
    scale = _units(data)
    point, *vertices = _ints(data, scale)
    _, _, den, w, _ = _triangle(point, *vertices)
    projected = [sum(n * x for n, x in zip(w, axis)) for axis in zip(*vertices)]
    q = np.array([x / (scale * den) for x in projected])
    gap = np.array([(den * x - y) / (scale * den) for x, y in zip(point, projected)])
    return np.array([n / den for n in w]), q, gap


def reference(p, tri):
    return reference_projection(p, tri)[0]


@test_utils.test(arch=ti.cpu)
def test_local_indices_and_nearby_interiors():
    u, v = [-15, 15, 0], [12, -9, 0]
    shared = [-6, 7, 1]
    eps = 2.0**-26
    folded = [0.5, eps, eps]
    # At the exact shared edge, one f32 implementation gives a spurious
    # 2**-24. The two true face weights on the right-angle fold are 2**-27.
    cases = [
        (shared, [[2, 2, 0], u, v], 1),
        (shared, [v, u, [-5, 4, 0]], 1),
        (folded, TRI, 2),
        (folded, [TRI[1], TRI[0], [0, 0, 2]], 2),
        ([0.5, -0.25, 1], TRI, 1),
        ([-0.5, -0.25, 1], TRI, 0),
        ([0, 0, 1], TRI, 0),
    ]
    for p, tri, feature in cases:
        for order in permutations(range(3)):
            x = np.array(tri)[list(order)]
            w = reference(p, x)
            assert np.count_nonzero(w) == feature + 1
            index = (np.argmax(w), np.argmin(w), -1)[feature]
            h = sample(p, *x)
            assert (h.hull, h.feature, h.index, h.unique) == (2, feature, index, 1)
            np.testing.assert_allclose(h.point, w @ x, rtol=0, atol=1e-14)

    # Off the exact grid and below the sign filter. Never snap to an edge.
    h = sample([0.5, 2.0**-56, 1], *TRI)
    assert (h.hull, h.feature, h.index, h.unique) == (-1, -1, -1, -1)
    assert not sample_witness([0.5, 2.0**-56, 1], *TRI).valid
    # The direct gap is representable but its squared norm underflows.
    h = sample_witness([0.5, 0.25, 2.0**-90], *TRI)
    assert h.local.hull == 2 and not h.valid


@test_utils.test(arch=ti.cpu)
def test_degenerate_weight_uniqueness():
    a, b = TRI[:2]
    for x, tri, hull, feature, sole in [
        (1, [a, b / 2, b], 1, 1, None),
        (3, [a, b / 2, b], 1, 0, 2),
        (-1, [a, a, b], 1, 0, None),
        (3, [a, a, b], 1, 0, 2),
        (1 / 3, [a, a, a], 0, 0, None),
    ]:
        for order in permutations(range(3)):
            t = np.array(tri)[list(order)]
            h = sample([x, 0, 1], *t)
            index = order.index(sole) if sole is not None else -1
            assert (h.hull, h.feature, h.index, h.unique) == (hull, feature, index, int(sole is not None))
            assert not sample_witness([x, 0, 1], *t).valid
            np.testing.assert_array_equal(np.array(h.weights) @ t, h.point)


@test_utils.test(arch=ti.cpu)
def test_witness_and_material_interpolation():
    # First material coordinate isolates a single corner, so losing a tiny
    # positive coefficient cannot hide behind the accuracy of the point.
    rest = np.array([[1, 3, 0], [0, -1, 2], [0, 2, 4]], dtype="f")
    unit = TRI / 2
    cases = [
        ([-6, 7, 1], [[2, 2, 0], [-15, 15, 0], [12, -9, 0]]),
        # 1 - x rounds to y, although the first weight is exactly 2**-26.
        ([0.25 - 2.0**-26, 0.75, 0.375], unit),
        # An edge projection near a vertex can tie a rounded endpoint.
        ([1 - 2.0**-24, -0.125, 1], unit),
    ]
    rows, attrs = [], []
    for p, tri in cases:
        for order in permutations(range(3)):
            rows.append([p, *np.array(tri)[list(order)]])
            attrs.append(rest[list(order)])
    boundary = len(rows)
    rng = np.random.default_rng(5001)
    rows.extend(rng.uniform(-1, 1, (96, 4, 3)))
    attrs.extend([rest] * 96)
    rows = np.asarray(rows, dtype="f")
    n = len(rows)
    data = ti.Vector.field(3, ti.f32, shape=(n, 4))
    values = ti.Matrix.field(3, 3, ti.f32, shape=n)
    result = ti.Vector.field(3, ti.f32, shape=(n, 4))
    dist = ti.field(ti.f32, shape=n)
    flags = ti.Vector.field(4, ti.i32, shape=n)

    @ti.kernel
    def evaluate():
        for i in dist:
            p, a, b, c = data[i, 0], data[i, 1], data[i, 2], data[i, 3]
            raw = ti.geometry.closest_point_triangle(p, a, b, c)
            h = triangle_witness(p, a, b, c, raw)
            f = triangle_feature(p, a, b, c)
            matches = f.feature == h.local.feature and f.index == h.local.index
            same = (
                (h.point == raw.point).all() and (h.weights == raw.weights).all()
                and (h.delta == raw.delta).all() and h.distance_squared == raw.distance_squared
            )
            flags[i] = ti.Vector([h.valid, h.refined, ti.i32(matches), ti.i32(same)])
            result[i, 0], result[i, 1], result[i, 2] = h.point, h.weights, h.delta
            result[i, 3] = values[i].transpose() @ h.weights
            dist[i] = h.distance_squared

    data.from_numpy(rows)
    values.from_numpy(np.array(attrs))
    evaluate()
    valid, wide, matches, same = flags.to_numpy().T
    assert valid.all() and matches.all()
    assert wide[:boundary].all() and not wide[boundary:].any()
    assert same[boundary:].all()
    for i, (row, out, d2) in enumerate(zip(rows, result.to_numpy(), dist.to_numpy())):
        p, tri = row[0], row[1:]
        w, q, gap = reference_projection(p, tri)
        np.testing.assert_array_equal(out[1] > 0, w > 0)
        if i < boundary:
            np.testing.assert_array_equal(out[1], w.astype("f"))
            np.testing.assert_array_equal(out[0], q.astype("f"))
            np.testing.assert_array_equal(out[2], gap.astype("f"))
            assert out[3, 0] == np.float32(w @ attrs[i][:, 0])
        np.testing.assert_allclose(out, [q, w, gap, w @ attrs[i]], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(d2, gap @ gap, atol=2e-6, rtol=2e-6)


@test_utils.test(arch=ti.cpu, fast_math=False)
def test_direct_gap_and_rounded_point():
    center = 96.0
    tri = center + np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]])
    for step in (-1, 1):
        offset = step * float(np.spacing(np.float32(center)))
        p = np.array([center + offset, center, center])
        for x in permutations(tri):
            h = sample_witness(p, *x)
            assert h.valid and h.refined
            np.testing.assert_array_equal(h.point, p)
            np.testing.assert_allclose(h.delta, [offset / 3] * 3, atol=0, rtol=2e-7)
            np.testing.assert_allclose(h.distance_squared, offset**2 / 3, atol=0, rtol=2e-7)
            # p - h.point is zero, so only the direct gap gives a normal.
            m = sample_displacement(p + [1, 0, 0], np.array(x), p, np.array(x))
            assert m.tangent_valid
            np.testing.assert_allclose(m.normal, [step / np.sqrt(3)] * 3, atol=2e-7)
            np.testing.assert_allclose(m.tangent, [2 / 3, -1 / 3, -1 / 3], atol=2e-7)


@test_utils.test(arch=ti.cpu, fast_math=False)
def test_nearest_material_point():
    result = ti.types.struct(status=ti.i32, rate=ti.math.vec3, dp=ti.math.vec3, dx=ti.math.mat3)

    @ti.kernel
    def products(
        p: ti.math.vec3,
        x: ti.math.mat3,
        dp: ti.math.vec3,
        dx: ti.math.mat3,
        rest: ti.math.mat3,
        seed: ti.math.vec3,
        selected: ti.i32,
    ) -> result:
        a, b, c = x[0, :], x[1, :], x[2, :]
        stamp = ti.math.ivec4(0)
        raw = ti.geometry.closest_point_triangle(p, a, b, c)
        hit = triangle_witness(p, a, b, c, raw)
        frame = material_frame(a, b, c, hit, hit.local, stamp, selected and hit.valid)
        j = material_jvp(frame, stamp, rest, dx, dp)
        g = material_vjp(frame, stamp, rest, seed)
        assert j.status == g.status
        return result(j.status, j.value, g.center, g.x)

    rest = np.array([[1, -2, 0], [0, 1, 3], [-1, 2, 1]], float)
    seed = np.array([0.75, -0.5, 1.25])
    rng = np.random.default_rng(75)
    step = 2.0**-16
    for pos in ([0.5, 0.25, 1], [0.5, -0.5, 1], [-0.5, -0.25, 1]):
        p = np.array(pos)
        for _ in range(3):
            rates = rng.normal(size=(4, 3)).astype("f").astype(float)
            dp, dx = rates[0], rates[1:]
            r = products(p, TRI, dp, dx, rest, seed, 1)
            assert r.status == sliding.OK
            plus = reference(p + step * dp, TRI + step * dx)
            minus = reference(p - step * dp, TRI - step * dx)
            fd = (plus - minus) @ rest / (2 * step)
            np.testing.assert_allclose(r.rate, fd, atol=2e-6, rtol=2e-6)
            pair = np.array(r.dp) @ dp + (np.array(r.dx) * dx).sum()
            np.testing.assert_allclose(seed @ np.array(r.rate), pair, atol=2e-6, rtol=2e-6)

    def status(p, tri=TRI, selected=1):
        return products(p, tri, np.zeros(3), np.zeros((3, 3)), rest, seed, selected).status

    assert status([0.5, 0, 1]) == sliding.TRANSITION
    assert status([0.5 - 2.0**-25, 1.5, 0.375]) == sliding.TRANSITION
    assert status([0.5, 0.25, 2.0**-90]) == sliding.UNCERTAIN
    assert status([0.5, 2.0**-26, 2.0**-26]) == sliding.ZERO_DISTANCE
    assert status([0.5, 0.25, 1], selected=0) == sliding.UNCERTAIN
    assert status([0.5, 0, 1], TRI * [1, 0, 1]) == sliding.UNCERTAIN
    assert status([0.5, 2.0**-56, 1]) == sliding.UNCERTAIN


@test_utils.test(arch=ti.cpu)
def test_same_material_displacement():
    p = np.array([0.5, 0.25, 1.0])
    shift = np.array([0.25, -0.125, 0.5])
    common = sample_displacement(p, TRI, p + shift, TRI + shift)
    assert common.valid and common.tangent_valid
    np.testing.assert_array_equal(common.value, np.zeros(3))

    # The triangle translates under a stationary query. The spatial feet
    # coincide, yet the material point travels with the entire triangle.
    slide = np.array([0.25, 0, 0])
    moved = sample_displacement(p, TRI, p, TRI + slide)
    np.testing.assert_array_equal(sample(p, *TRI).point, sample(p, *(TRI + slide)).point)
    np.testing.assert_array_equal(moved.tangent, slide)

    # Only B moves. Its final weight is 1/4, the other two corners stay
    # fixed. Tracking independent feet even reverses the tangential sign.
    x0 = TRI.copy()
    x0[1] = [1, 0, 1]
    feet = sample(p, *TRI).point - sample(p, *x0).point
    assert feet.x == -0.25
    for order in permutations(range(3)):
        idx = list(order)
        h = sample_displacement(p, x0[idx], p, TRI[idx])
        assert h.valid and h.tangent_valid
        np.testing.assert_array_equal(h.value, [0.25, 0, -0.25])
        np.testing.assert_array_equal(h.normal, [0, 0, 1])
        np.testing.assert_array_equal(h.tangent, [0.25, 0, 0])

    # At an edge the radial normal can differ from the face normal.
    end = np.array([0.5, -0.75, 1.0])
    edge = sample_displacement(end + shift, TRI, end, TRI)
    normal = np.array([0, -0.6, 0.8])
    np.testing.assert_allclose(edge.normal, normal, atol=1e-7)
    np.testing.assert_allclose(edge.tangent, shift - normal * (normal @ shift), atol=1e-7)
    on_face = sample_displacement(p, TRI, p * [1, 1, 0], TRI)
    assert on_face.valid and not on_face.tangent_valid
    np.testing.assert_array_equal(on_face.value, [0, 0, 1])
    assert not sample_displacement(p, TRI, p, TRI * [1, 0, 1]).valid
    assert not sample_displacement(p, TRI, [0.5, 2.0**-56, 1], TRI).valid


@test_utils.test(arch=ti.cpu, fast_math=False)
def test_displacement_products():
    result = ti.types.struct(
        js=ti.i32, gs=ti.i32, frozen=ti.math.vec3, total=ti.math.vec3,
        p0=ti.math.vec3, x0=ti.math.mat3, p1=ti.math.vec3, x1=ti.math.mat3,
    )

    @ti.kernel
    def products(
        x0: ti.math.mat3, p1: ti.math.vec3, x1: ti.math.mat3,
        dp0: ti.math.vec3, dx0: ti.math.mat3, dp1: ti.math.vec3, dx1: ti.math.mat3,
        seed: ti.math.vec3, selected: ti.i32, version: ti.i32,
    ) -> result:
        a, b, c = x1[0, :], x1[1, :], x1[2, :]
        h = triangle_witness(p1, a, b, c, ti.geometry.closest_point_triangle(p1, a, b, c))
        frame = material_frame(a, b, c, h, h.local, ti.math.ivec4(0), selected and h.valid)
        stamp = ti.math.ivec4(version)
        j = displacement_jvp(frame, stamp, x0, x1, dp0, dx0, dp1, dx1)
        g = displacement_vjp(frame, stamp, x0, x1, seed)
        return result(j.status, g.status, j.frozen, j.total, g.p0, g.x0, g.p1, g.x1)

    rng = np.random.default_rng(71)
    step = 2.0**-16
    seed = np.array([0.75, -0.5, 1.25])
    p0 = np.array([0.25, 0.5, 0.75])
    initial = np.array([[0, 0, 0], [1, 0, 1], [0, 3, -0.5]])
    for pos in ([0.5, 0.25, 1], [0.5, -0.5, 1], [-0.5, -0.25, 1]):
        p1 = np.array(pos)
        rates = rng.normal(size=(8, 3)).astype("f").astype(float)
        dp0, dp1 = rates[:2]
        for order in permutations(range(3)):
            idx = list(order)
            x0, x1 = initial[idx], TRI[idx]
            dx0, dx1 = rates[2:5][idx], rates[5:][idx]
            r = products(x0, p1, x1, dp0, dx0, dp1, dx1, seed, 1, 0)
            assert r.js == r.gs == sliding.OK
            beta = reference(p1, x1)

            def evaluate(t, frozen):
                a, b = x0 + t * dx0, x1 + t * dx1
                u, v = p0 + t * dp0, p1 + t * dp1
                w = beta if frozen else reference(v, b)
                return (w @ b - v) - (w @ a - u)

            for frozen, rate in [(True, r.frozen), (False, r.total)]:
                fd = (evaluate(step, frozen) - evaluate(-step, frozen)) / (2 * step)
                np.testing.assert_allclose(rate, fd, atol=2e-6, rtol=2e-6)
                gp, gx = np.array(r.p0), np.array(r.x0)
                fp, fx = (-gp, -gx) if frozen else (np.array(r.p1), np.array(r.x1))
                pair = gp @ dp0 + (gx * dx0).sum() + fp @ dp1 + (fx * dx1).sum()
                np.testing.assert_allclose(seed @ np.array(rate), pair, atol=2e-6, rtol=2e-6)
            if np.count_nonzero(beta) > 1:
                assert not np.allclose(r.frozen, r.total)

    # With only dp1 = e_x, the end weight on B grows at rate 1/2.
    zero = np.zeros_like(TRI)
    r = products(initial, [0.5, 0.25, 1], TRI, zero[0], zero, [1, 0, 0], zero, seed, 1, 0)
    assert r.js == r.gs == sliding.OK
    np.testing.assert_array_equal(r.frozen, [-1, 0, 0])
    np.testing.assert_array_equal(r.total, [-0.5, 0, -0.5])

    def check(status, p, tri=TRI, selected=1, version=0):
        r = products(initial, p, tri, dp0, dx0, dp1, dx1, seed, selected, version)
        assert r.js == r.gs == status

    check(sliding.TRANSITION, [0.5, 0, 1])
    check(sliding.ZERO_DISTANCE, [0.5, 0.25, 0])
    check(sliding.UNCERTAIN, [0.5, 0, 1], TRI * [1, 0, 1])
    check(sliding.UNCERTAIN, [0.5, 2.0**-56, 1])
    check(sliding.UNCERTAIN, p0, selected=0)
    check(sliding.STALE, p0, version=1)
