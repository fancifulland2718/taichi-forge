import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._paths.chain import ChainIndex, Chains, envelope

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def make(p, e, o, r, w=1):
    x, v, out = [ti.Vector.field(3, ti.f32, shape=w * len(p)) for _ in range(3)]
    x.from_numpy(np.tile(np.array(p, "f"), (w, 1)))
    return Chains(p, e, o, r, w, x, v, out)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_material_or_nearest():
    p = np.array([[0.2, 0, 0], [0, 0.3, 0], [0, 0, 0], [0.2, 0.3, 0]], "f")
    a = make(p, [[2, 0], [1, 3]], [0, 1, 2], [0.018, 0.025], 2)
    vel = np.arange(24, dtype="f").reshape(2, 4, 3) / 10
    a.v.from_numpy(vel.reshape(-1, 3))
    a.update_all()
    i, t = a.bind(0, 0.1)

    @ti.kernel
    def check(w: ti.i32, y: ti.f32) -> ti.types.vector(8, ti.f32):
        h = a.sphere(w, 0, ti.Vector([0.1, y, 0.0]), 0.07)
        m = a.sample(w, 0, i, t)
        return ti.Vector(
            [h.gap, h.sample.t, h.first.y, h.second.y, m.position.x, m.material, m.arclength, m.velocity.y]
        )

    np.testing.assert_allclose(check(0, 0.08), [-0.008, 0.5, 0.018, 0.01, 0.1, 0.1, 0.1, 0.4], atol=1e-7)
    assert check(1, 0.09)[0] == pytest.approx(0.002, abs=1e-7)
    assert np.hypot(0.1, 0.08) - 0.088 == pytest.approx(0.040062485)
    a.x[4] = [0.4, 0, 0]
    a.update_all()
    np.testing.assert_allclose(check(1, 0.08), [-0.008, 0.25, 0.018, 0.01, 0.2, 0.1, 0.2, 1.6], atol=2e-7)

    @ti.kernel
    def transfer() -> ti.math.ivec4:
        m = a.sample(1, 0, i, t)
        b = a.sphere(0, 1, ti.Vector([0.1, 0.3, 0.0]), 0.01)
        a.update(0, 1)
        z = a.scatter_add(b.sample, ti.math.vec3(1.0))
        u = a.scatter_add(m, ti.Vector([1.0, 2.0, 3.0]))
        return ti.Vector([b.sample.segment, b.normal_valid, z, u])

    np.testing.assert_array_equal(transfer(), [1, 0, 0, 1])
    F = a.out.to_numpy().reshape(2, 4, 3).astype(float)
    J = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(F[0], 0)
    np.testing.assert_array_equal(F[1].sum(0), J)
    x = a.x.to_numpy()[4:].astype(float)
    origin = np.array([0.32, 0.2, 0.17])
    y = x[[0, 2]].mean(0)
    moment = np.cross(x - origin, F[1]).sum(0)
    np.testing.assert_allclose(moment, np.cross(y - origin, J))
    np.testing.assert_allclose((vel * F).sum(), vel[1, [0, 2]].mean(0) @ J)
    np.testing.assert_allclose(np.cross(y + [0, 0.018, 0] - origin, J) - moment, [0.054, 0, -0.018], atol=1e-12)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ties_and_collapsed_chain():
    p = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0], [1, 2, 0], [-1, 2, 0]], "f")
    e = [[0, 1], [1, 2], [2, 3], [3, 4]]
    for bad in (e + [[4, 0]], [[1, 1]], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            make(p, bad, [0, len(bad)], [0.1])
    a = make(p, e, [0, 4], [0.1])
    a.update_all()
    assert a.bind(0, 1) == (0, 1.0)

    @ti.kernel
    def flags(y: ti.f32) -> ti.types.vector(5, ti.i32):
        h = a.sphere(0, 0, ti.Vector([0.0, y, 0.0]), 0.1)
        return ti.Vector([h.sample.segment, h.shared, h.ambiguous, h.normal_valid, h.sample.valid])

    np.testing.assert_array_equal(flags(-1), [0, 1, 0, 1, 1])
    np.testing.assert_array_equal(flags(1), [0, 0, 1, 0, 1])
    a.x[0] = p[1]
    a.update_all()
    np.testing.assert_array_equal(flags(-1), [-1, 0, 0, 0, 0])


def test_variable_envelope():
    lo, hi = envelope([0, 0, 0], [1, 0, 0], 0.05, 0.3)
    for t in np.linspace(0, 1, 51):
        r = 0.05 + 0.25 * t
        assert (lo <= np.array([t, 0, 0]) - r + 1e-15).all() and (hi >= np.array([t, 0, 0]) + r - 1e-15).all()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_refit_folded_segments():
    rng = np.random.default_rng(3401)
    p = rng.normal(size=(40, 3)).astype("f")
    e = np.column_stack((np.arange(39), np.arange(1, 40)))
    a = make(p, e, [0, 2, 39], [0.2, 0.1], 2)
    a.update_all()
    tree = ChainIndex(a, 1, 1)
    points = ti.Vector.field(3, ti.f32, shape=128)
    centers = rng.normal(size=(128, 3)).astype("f")
    centers[:6] = p[3:9]
    points.from_numpy(centers)

    @ti.kernel
    def compare(stale: ti.i32) -> ti.i32:
        errors = 0
        for i in points:
            b = tree.sphere(points[i], 0.1)
            h = a.sphere(1, 1, points[i], 0.1)
            if stale:
                errors += b.sample.valid
            elif (
                b.sample.segment != h.sample.segment
                or b.sample.t != h.sample.t
                or b.gap != h.gap
                or b.shared != h.shared
                or b.ambiguous != h.ambiguous
            ):
                errors += 1
        return errors

    assert compare(0) == 0
    a.x.from_numpy(np.concatenate((p, p[::-1])))
    a.update_all()
    assert compare(1) == 0
    tree.refit()
    assert compare(0) == 0


@test_utils.test(arch=ARCHS, fast_math=False)
def test_batch_arc_matches_sequential_publication():
    # A partial workgroup, two different chains and three independent epochs.
    n = 2 * max(1, ti.cfg.default_gpu_block_dim) + 7
    p = np.random.default_rng(27).normal(size=(n + 1, 3)).astype("f")
    e = np.column_stack((np.arange(n), np.arange(1, n + 1)))
    offsets = [0, n - 3, n]
    a = make(p, e, offsets, [0.01, 0.02], 3)
    b = make(p, e, offsets, [0.01, 0.02], 3)

    @ti.kernel
    def sequential():
        for w in range(3):
            b.update(w, 1)

    for path in (a, b):
        path.version[2] = 2147483646
        path.arc.fill(-1.0)

    def compare():
        a.update_all()
        sequential()
        np.testing.assert_array_equal(a.arc.to_numpy(), b.arc.to_numpy())
        np.testing.assert_array_equal(a.ok.to_numpy(), b.ok.to_numpy())
        np.testing.assert_array_equal(a.version.to_numpy(), b.version.to_numpy())

    compare()
    changed = np.tile(p, (3, 1, 1))
    changed[0, 2] = changed[0, 1]
    # The final nonzero length is too short to advance this f32 prefix.
    changed[1, -4:] = [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 2.0**-25, 0]]
    changed[2] *= 2
    for path in (a, b):
        path.x.from_numpy(changed.reshape(-1, 3))
    compare()
    np.testing.assert_array_equal(a.ok.to_numpy(), [[0, 1], [1, 0], [0, 0]])
