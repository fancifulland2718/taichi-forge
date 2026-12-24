import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._material.area_window import AreaWindow

from benchmarks.geometry_area_window import bind, reference, square
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_positive_part_and_missing_center():
    x, t = square(1)
    fan = np.vstack([x, [0, 0, 0]]).astype("f")
    patches = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
    for vertices, faces in [(x, t), (fan, patches)]:
        view, rest = bind(vertices, faces)
        values = vertices.copy()
        values[:, 2] = vertices[:, 0]
        view.v.from_numpy(values)
        table = AreaWindow(view, rest, (1, 1), (1, 1))
        table.forward()
        assert abs(table.integral.to_numpy()[0, 0, 0, 2]) < 1e-7
        assert table.positive[0, 0, 0] == pytest.approx(0.125, abs=1e-8)
        if len(vertices) == 4:
            assert np.sum(
                table.weights * np.maximum(values[table.nodes, 2], 0)
            ) == pytest.approx(0.25)
        values.fill(0)
        if len(vertices) == 5:
            values[-1, 2] = 1
        view.v.from_numpy(values)
        table.forward()
        assert table.positive[0, 0, 0] == pytest.approx(
            1 / 3 if len(vertices) == 5 else 0, abs=2e-8
        )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_rational_reference_and_affine_invariance():
    for n in (1, 2):
        x, t = square(n)
        if n == 1:
            t = np.array([[0, 1, 2], [2, 1, 3]])
        x = x[:, [2, 0, 1]] + [2, 4, 8]
        origin = [2, 4, 8]
        axes = [[0, 1, 0], [0, 0, 1]]
        mapping = np.roll(np.arange(len(x)), 2)
        view, rest = bind(x, t[::-1].copy(), mapping=mapping)
        values = np.zeros_like(rest)
        values[:, 2] = 0.5 * (rest[:, 1] - 4) - 1.75 * (rest[:, 2] - 8) + 0.0625
        view.v.from_numpy(values)
        table = AreaWindow(view, rest, (1.25, 0.75), (3, 7), center=origin, axes=axes)
        table.forward()
        expected = reference(
            x, t, values[mapping, 2], (3, 7), (1.25, 0.75), origin, axes, True
        )
        linear = reference(x, t, values[mapping, 2], (3, 7), (1.25, 0.75), origin, axes)
        np.testing.assert_allclose(
            table.positive.to_numpy()[0], expected, rtol=2e-6, atol=1e-10
        )
        np.testing.assert_allclose(
            table.integral.to_numpy()[0, :, :, 2], linear, rtol=2e-6, atol=3e-9
        )
        assert table.covered.sum() == pytest.approx(0.75)
        if n == 1:
            previous = expected
        else:
            np.testing.assert_array_equal(expected, previous)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_stitched_transpose_and_world_isolation():
    x, t = square(1)
    x = np.vstack([x, x[[0, 3]]])
    t[1] = [4, 5, 2]
    view, rest = bind(x, t, 2, layout="columns")
    window = AreaWindow(view, rest, (1, 1), (3, 5), stitch=[0, 1, 2, 3, 0, 3])
    u = np.stack((x + [0.125, 0, 0.25], -2 * x), axis=1).astype("f")
    u[4:] = 99
    view.v.from_numpy(u)
    window.forward()
    seeds = np.zeros((2, 3, 5, 3), "f")
    seeds[0] = np.random.default_rng(44).normal(size=(3, 5, 3))
    p = ti.Vector.field(3, ti.f32, shape=seeds.shape[:-1])
    p.from_numpy(seeds)
    view.out.fill(0)
    window.transpose_add(p)
    loads = view.out.to_numpy().astype(float)
    assert not loads[:, 1].any() and not loads[4:].any()
    pressure = seeds[0].astype(float)
    expected = pressure / 15
    i, j = np.indices((3, 5))
    centers = np.stack(((j + 0.5) / 5 - 0.5, 0.5 - (i + 0.5) / 3, i * 0), axis=-1)
    origin = [0.23, -0.31, 1.1]
    np.testing.assert_allclose(loads[:, 0].sum(0), expected.sum((0, 1)), atol=1e-7)
    np.testing.assert_allclose(
        np.cross(x - origin, loads[:, 0]).sum(0),
        np.cross(centers - origin, expected).sum((0, 1)),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.sum(loads * u),
        np.sum(window.integral.to_numpy().astype(float) * seeds),
        atol=1e-7,
    )
    np.testing.assert_allclose(window.averages()[0][1], -2 * centers, atol=2e-7)
    seeds[1, 0, 0, 1] = np.nan
    p.from_numpy(seeds)
    with pytest.raises(ValueError):
        window.transpose_add(p)
    np.testing.assert_array_equal(loads, view.out.to_numpy())


@test_utils.test(arch=ARCHS, fast_math=False)
def test_single_layer_budget_and_replacement():
    x, t = square(1)
    # The missing half and the duplicate half have equal area.
    view, rest = bind(x, np.stack((t[0], t[0])))
    with pytest.raises(ValueError, match="overlapping"):
        AreaWindow(view, rest, (1, 1), (1, 1))
    view, rest = bind(x, t)
    with pytest.raises(OverflowError):
        AreaWindow(view, rest, (1, 1), (1, 1), budget=1)
    with pytest.raises(ValueError, match="degenerate"):
        AreaWindow(view, rest, (1, 1), (1, 1), axes=[[0, 1, 0], [0, 0, 1]])
    table = AreaWindow(view, rest, (2, 1), (1, 4))
    view.v.fill(1)
    table.forward()
    full, covered = table.averages()
    assert np.isnan(covered[0, 0, 0]).all() and (full[0, 0, 0] == 0).all()
    newer = table.replace(rest + [3, 0, 0], (2, 1), (2, 3))
    with pytest.raises(ValueError):
        table.forward()
    newer.forward()
    assert not newer.count and np.isnan(newer.averages()[1]).all()
    huge = np.array([[-3, -2, 0], [3, -2, 0], [0, 4, 0]], "f")
    v, p = bind(huge, np.array([[0, 1, 2]]))
    outer = AreaWindow(v, p, (1, 1), (2, 3))
    np.testing.assert_allclose(outer.covered, 1 / 6)
    sliver = AreaWindow(view, rest, (1, 1), (1, 1), center=(1 - 2**-22, 0, 0))
    assert sliver.covered.item() == 2**-22
    # A vanishing corner, still representable when area and fractions
    # are stored separately. It must not turn into an empty pixel.
    tiny = np.array([[0, 0, 0], [2.0**-65, 0, 0], [0, 2.0**-65, 0]], "f")
    view, ref = bind(tiny, np.array([[0, 1, 2]]))
    view.v.fill(1)
    corner = AreaWindow(view, ref, (1, 1), (1, 1))
    corner.forward()
    assert corner.count == 1 and corner.covered.item() == 2.0**-131
    assert corner.averages(positive=True)[1].item() == pytest.approx(1.0)


@test_utils.test(arch=ARCHS, fast_math=False)
def test_hole_oblique_patch_moments_and_crossings():
    x, t = square(4)
    # Vary z to ensure the lever arm is on the actual face. Only xy
    # enters the measure. Leave out one square, keeping the source IDs.
    x[:, 2] = 0.5 * x[:, 0] - 0.25 * x[:, 1]
    rows = np.delete(np.arange(len(t)), [10, 11])[::-1].copy()
    view, rest = bind(x, t, rows=rows)
    table = AreaWindow(view, rest, (1, 1), (4, 4))
    assert table.covered[2, 1] == 0 and table.covered.sum() == 15 / 16
    assert set(table.face) == set(rows)
    v = x.copy()
    v[:, 2] = 0.25 + x[:, 0] + 2 * x[:, 1]
    view.v.from_numpy(v)
    table.forward()
    expected = reference(x, t[rows], v[:, 2], (4, 4), positive=True)
    np.testing.assert_allclose(
        table.positive.to_numpy()[0], expected, rtol=1e-6, atol=1e-12
    )
    pressure = ti.Vector.field(3, ti.f32, shape=(1, 4, 4))
    pressure.fill(1)
    view.out.fill(0)
    table.transpose_add(pressure)
    arms = x[t[rows]].mean(1, dtype=float)
    np.testing.assert_allclose(
        np.cross(x, view.out.to_numpy()).sum(0),
        np.cross(arms, np.ones_like(arms)).sum(0) / 32,
        atol=1e-7,
    )
    view.enabled[0] = 0
    with pytest.raises(ValueError):
        table.forward()
    with pytest.raises(ValueError):
        table.averages()
