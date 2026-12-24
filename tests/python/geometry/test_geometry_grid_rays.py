import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import GridRays

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def probe(query):
    @ti.kernel
    def evaluate(
        o: ti.math.vec3,
        d: ti.math.vec3,
        lo: ti.f32,
        hi: ti.f32,
        k: ti.i32,
        budget: ti.i32,
    ) -> ti.types.vector(13, ti.f64):
        a = query.event(o, d, lo, hi, k, budget)
        return ti.Vector(
            [
                ti.cast(a.kind, ti.f64),
                a.t,
                a.end,
                ti.cast(a.before, ti.f64),
                ti.cast(a.after, ti.f64),
                ti.cast(a.cell.x, ti.f64),
                a.local.x,
                a.gradient.x,
                a.gradient.y,
                a.gradient.z,
                ti.cast(a.gradient_valid, ti.f64),
                ti.cast(a.visited, ti.f64),
                ti.cast(a.count, ti.f64),
            ]
        )

    return lambda o, d, lo=0.0, hi=1.0, k=0, budget=64: np.array(
        evaluate(o, d, lo, hi, k, budget)
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_f32_extrema_scaling_and_gradient_validity():
    xyz = np.indices((2,) * 3)
    grid = ti.field(ti.f32, shape=(2,) * 3)
    query = GridRays(grid, 0.0, 1.0, precision="f32")

    @ti.kernel
    def hit(o: ti.math.vec3, d: ti.math.vec3, k: ti.i32) -> ti.math.vec4:
        h = query.event(o, d, 0.0, 1.0, k)
        return ti.math.vec4(h.kind, h.t, h.gradient_valid, h.gradient.x)

    for exponent in (-120, -80, 0, 80, 120):
        scale = 2.0**exponent
        grid.from_numpy((np.array([-9, 13, -13, 9])[xyz.sum(0)] * scale).astype("f"))
        for k, kind in enumerate((query.ENTER, query.EXIT, query.ENTER, query.MISS)):
            h = hit([0] * 3, [1] * 3, k)
            assert h[0] == kind
            if kind != query.MISS:
                assert abs(h[1] - 0.25 * (k + 1)) < 5e-7
        grid.from_numpy(((xyz[0] - 0.5) * scale).astype("f"))
        h = hit([0] * 3, [1] * 3, 0)
        np.testing.assert_array_equal(h.to_numpy(), [query.ENTER, 0.5, 1, scale])

    for axis in range(3):
        o, d = np.zeros(3), np.ones(3)
        o[axis], d[axis] = 0.5, 0.0
        x, y = xyz[(axis + 1) % 3], xyz[(axis + 2) % 3]
        for sign in (-1, 0, 1):
            # Along this ray the restriction is ((u - 1/2)^2 + offset)/2.
            # Adding offset directly into the expanded constant rounds it away.
            offset = sign * 2.0**-28
            grid.from_numpy(np.where(xyz[axis], offset, (x - 0.5) * (y - 0.5)).astype("f"))
            roots = [hit(o, d, k) for k in range(3)]
            if sign < 0:
                assert [r[0] for r in roots] == [query.EXIT, query.ENTER, query.MISS]
                np.testing.assert_allclose([r[1] for r in roots[:2]], [0.5 - 2**-14, 0.5 + 2**-14], atol=2e-7)
            elif sign == 0:
                assert roots[0][0] == query.TOUCH and roots[1][0] == query.MISS
            else:
                assert roots[0][0] == query.MISS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_grid_rays_f32_rounded_knot_is_not_a_touch():
    field = ti.field(ti.f32, shape=(2, 2, 3))
    query = GridRays(field, 0.0, 1.0, inside_high=False, precision="f32")

    @ti.kernel
    def cast(x: ti.f32, y: ti.f32, a: ti.f32, b: ti.f32) -> ti.i32:
        return query.event(ti.math.vec3(x, y, 0), ti.math.vec3(0, 0, 1), a, b).kind

    # Two bilinear patches from a sampled sphere. At z=1 the exact
    # interpolants have opposite signs, but both can round to zero.
    for x, y, center, sign in [
        (0.3499917984, 0.6922898293, [[0.023962745, -0.0037386224], [0.01095, -0.017704813]], 1),
        (0.7868199348, 0.448923111, [[0.012150151, 0.029745953], [-0.013845137, 0.0048952647]], -1),
    ]:
        x, y = float(np.float32(x)), float(np.float32(y))
        surface = np.asarray(center, dtype="f")
        assert np.sign([1 - x, x] @ surface.astype(float) @ [1 - y, y]) == sign
        samples = np.full((2, 2, 3), 0.01, dtype="f")
        samples[:, :, 1] = surface
        field.from_numpy(samples)
        for a, b in [(0, 2), (0, 1), (1, 2)]:
            assert cast(x, y, a, b) == query.UNCERTAIN

    samples[:, :, 1] = 0
    field.from_numpy(samples)
    assert cast(x, y, 0, 2) == query.TOUCH
    assert cast(x, y, 0, 1) == query.ENDPOINT
    samples[:, :, 2] = 0
    field.from_numpy(samples)
    assert cast(x, y, 0, 2) == query.LEVEL


@test_utils.test(arch=ARCHS, fast_math=False)
def test_grid_rays_keep_small_isovalue_at_off_center_saddles():
    x, y, _ = np.indices((2,) * 3)
    field = ti.field(ti.f32, shape=(2,) * 3)
    shift = 2.0**-28
    query = GridRays(field, 0.0, 1.0, level=shift, precision="f32")

    @ti.kernel
    def cast(k: ti.i32) -> ti.math.vec2:
        h = query.event(ti.math.vec3(0), ti.math.vec3(1), 0.0, 1.0, k)
        return ti.math.vec2(h.kind, h.t)

    for t in (0.25, 0.5, 0.75):
        field.from_numpy(((x - t) * (y - t)).astype("f"))
        a, b = cast(0), cast(1)
        assert (a[0], b[0], cast(2)[0]) == (query.EXIT, query.ENTER, query.MISS)
        np.testing.assert_allclose([a[1], b[1]], [t - 2**-14, t + 2**-14], atol=2e-7)
        field.from_numpy((-(x - t) * (y - t)).astype("f"))
        assert cast(0)[0] == query.MISS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_monotone_partition_and_continuation():
    xyz = np.indices((2,) * 3)
    x = ti.field(ti.f32, shape=(2,) * 3)
    x.from_numpy(np.array([7, 29, 3, 25], "f")[xyz.sum(0)] / 32 - 0.5)
    cast = probe(GridRays(x, 0.0, 1.0))
    for direction in (1, -1):
        o = [(1 - direction) / 2] * 3
        d = [direction] * 3
        for k, expected in enumerate((0.25, 0.5, 0.75)):
            h = cast(o, d, k=k)
            assert h[0] == (GridRays.ENTER if (-1) ** k * direction > 0 else GridRays.EXIT)
            np.testing.assert_allclose(h[1:3], expected, atol=1e-12, rtol=0)
            assert h[10] == 1 and h[11] == 1
        assert cast(o, d, k=3)[0] == GridRays.MISS
    # The endpoints have equal signs but enclose two roots or a tangency.
    for shift in (0.0, 2.0**-22):
        x.from_numpy(((xyz[0] - 0.5) * (xyz[1] - 0.5) - shift).astype("f"))
        a = cast([0] * 3, [1] * 3)
        if shift:
            b = cast([0] * 3, [1] * 3, k=1)
            assert (a[0], b[0]) == (GridRays.EXIT, GridRays.ENTER)
            np.testing.assert_allclose(
                [a[1], b[1]], [0.5 - 2**-11, 0.5 + 2**-11], atol=1e-12, rtol=0
            )
        else:
            assert a[0] == GridRays.TOUCH and a[1] == 0.5 and a[10] == 0
            assert cast([0] * 3, [1] * 3, k=1)[0] == GridRays.MISS
    # A tiny nonzero extremum next to a saddle must not be accepted as a root.
    g = ((xyz[0] - 0.5) * (xyz[1] - 0.5)).astype("f")
    g[:, :, 1] = 2.0**-43
    x.from_numpy(g)
    assert cast([0.0, 0.0, 0.5], [1.0, 1.0, 0.0])[0] == GridRays.UNCERTAIN


@test_utils.test(arch=ARCHS, fast_math=False)
def test_phase_and_closed_bounds():
    x = ti.field(ti.f32, (10, 2, 2))
    data = np.zeros(x.shape, "f")
    data[5] = 9 / 16
    x.from_numpy(data)
    cast = probe(GridRays(x, 0.0, 1.0, 0.5))
    for start in (0.0, 2.0):
        for speed in (0.25, 1.0, 2.0):
            for k, t in enumerate((44 / 9, 46 / 9)):
                h = cast([start, 0.5, 1.0], [speed, 0.0, 0.0], 0.0, 40.0, k)
                assert h[0] == (GridRays.ENTER if k == 0 else GridRays.EXIT)
                np.testing.assert_allclose(
                    start + speed * h[1], t, rtol=0, atol=2.0e-12
                )
    assert cast([0.0, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0, 9.0, budget=2)[0] == GridRays.EXHAUSTED
    assert cast([0.0, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0, 4.0)[0] == GridRays.MISS
    assert cast([0.0, 0.5, 0.5], [1.0, 0.0, 0.0], 5.0, 9.0)[0] == GridRays.EXIT
    assert cast([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])[0] == GridRays.INVALID
    data[5] = 1.0
    x.from_numpy(data)
    for lo, hi in ((0.0, 4.5), (4.5, 4.5), (4.5, 5.0)):
        h = cast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], lo, hi)
        assert h[0] == GridRays.ENDPOINT and h[1] == 4.5
    assert cast([5.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0, 0.0)[0] == GridRays.ENTER
    data[5] = 0.5
    x.from_numpy(data)
    h = cast([0.0] * 3, [1.0, 0.0, 0.0], 0.0, 9.0)
    assert h[0] == GridRays.TOUCH and h[1] == 5 and h[5] == 4 and h[7] == 0.5
    assert cast([0.0] * 3, [1.0, 0.0, 0.0], 0.0, 9.0, k=1)[0] == GridRays.MISS
    data[4:7] = 0.5
    x.from_numpy(data)
    h = cast([0.0] * 3, [1.0, 0.0, 0.0], 0.0, 9.0)
    np.testing.assert_array_equal(h[:5], [GridRays.LEVEL, 4, 6, -1, -1])
    assert cast([0.0] * 3, [1.0, 0.0, 0.0], 0.0, 9.0, k=1)[0] == GridRays.MISS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_missing_support_extension_and_knots():
    a = ti.field(ti.f32, (4,) * 3)
    mask = ti.field(ti.i32, a.shape)
    mask.fill(1)
    a.from_numpy((1 - np.indices(a.shape)[0]).astype("f"))
    r = probe(
        GridRays(
            a,
            [-2.0, 0.0, 0.0],
            [2.0, 1.0, 1.0],
            inside_high=False,
            mask=mask,
            upper=[6.0, 4.0, 4.0],
        )
    )
    o, d = [-2.0, 0.0, 0.0], [2.0, 1.0, 1.0]
    h = r(o, d, 0.0, 4.0)
    assert h[0] == GridRays.ENTER and h[1] == 1 and h[5] == 0 and h[7] == -0.5
    assert r(o, d, 0.0, 4.0, k=1)[0] == GridRays.MISS
    mask[0, 1, 1] = 0
    assert r(o, d, 0.0, 4.0)[0] == GridRays.INVALID
    h = r(o, [2.0, 0.0, 0.0], 0.0, 4.0)
    assert h[0] == GridRays.ENTER
    mask[1, 1, 0] = 0
    h = r(o, [2.0, 0.0, 0.0], 0.0, 4.0)
    assert h[0] == GridRays.ENTER and h[10] == 0
    mask.fill(1)
    h = r([-2.0, 3.5, 1.0], [1.0, 0.0, 0.0], 0.0, 9.0)
    assert h[0] == GridRays.ENTER and h[1] == 2 and h[8] == 0.0
    assert r([-2.0, 4.5, 1.0], [1.0, 0.0, 0.0], 0.0, 9.0)[0] == GridRays.MISS
    # Oblique slab entry and exit must use the same times as the DDA.
    a.fill(1.0)
    assert r([0.33, 0.09, -1.0], [0.35, 0.16, 1.0], 0.0, 6.0)[0] == GridRays.MISS


def test_rational_reference_and_phase():
    from benchmarks.geometry_grid_rays import example, reference

    grid, rays = example()

    def samples(x):
        path = []
        while x < 6:
            path.append(x)
            density = np.interp(x, np.arange(len(grid)), grid[:, 0, 0])
            if density > 0.5:
                break
            x += 0.5 * (2.5 if density < 0.125 else (1.5 if density < 0.3 else 1.0))
        return path

    assert samples(0)[-1] == 5
    assert samples(2) == [2, 3.25, 4.5, 5.25, 5.75]
    for ray in rays:
        roots = reference(grid, 0, 1, 0.5, ray[:3], ray[3:6], *ray[6:])
        np.testing.assert_allclose(
            sorted(float(ray[0]) + a * float(ray[3]) for a, b in roots),
            [44 / 9, 46 / 9],
            atol=2e-14,
            rtol=0,
        )
    x, y, z = np.indices((2, 2, 2))
    double = ((x - 0.5) * (y - 0.5)).astype("f")
    assert reference(double, 0, 1, 0, [0] * 3, [1] * 3, 0, 1) == [(0.5, 0.5)]
    assert reference(double * 0, 0, 1, 0, [0] * 3, [1] * 3, 0, 1) == [(0.0, 1.0)]


@test_utils.test(arch=ARCHS, fast_math=False)
def test_oblique_exit_replay_and_translation():
    x = ti.field(ti.f32, (24,) * 3)
    x.fill(0.0)
    r = probe(GridRays(x, 0.0, 1 / 24, 0.5, upper=1.0))
    for d in ([0.35, 0.16, 1.0], [-0.41, 0.293, 1.0]):
        v = np.array(d) / np.linalg.norm(d)
        h = r(0.5 - v, v, 0.0, 3.0)
        assert h[0] == GridRays.MISS and h[11] > 24
    # Translate the slab and origin, retaining a non-unit direction.
    a = np.zeros(x.shape, "f")
    a[5] = 9 / 16
    x.from_numpy(a)
    q = probe(GridRays(x, [-16.0, 3.0, 1.0], 1.0, 0.5))
    h = q([-14.0, 4.0, 1.0], [2.0, 0.0, 0.0], 0.25, 6.0)
    assert h[0] == GridRays.ENTER
    np.testing.assert_allclose(h[1], 13 / 9, rtol=0, atol=1e-13)


@test_utils.test(arch=ARCHS)
def test_grid_storage_contract():
    import pytest

    grid = ti.field(ti.f32, (2, 2, 2))
    offset = ti.field(ti.i32, (2, 2, 2), offset=(1, 0, 0))
    with pytest.raises(ValueError, match="zero-based"):
        GridRays(grid, 0, 1, mask=offset, precision="f32")
    with pytest.raises(TypeError, match="scalar Field"):
        GridRays(ti.Vector.field(3, ti.f32, (2, 2, 2)), 0, 1, precision="f32")
