import array
from itertools import product

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.features.linear_contact import (
    BAND,
    CLEAR,
    CONTACT,
    INITIAL,
    INVALID,
    UNRESOLVED,
)
from taichi_forge.examples.features.segment_contact import closest, query
from taichi_forge.geometry._core.capabilities import has_f64

from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@ti.kernel
def static_batch(x: ti.types.ndarray(ti.f32, 3), y: ti.types.ndarray(ti.f64, 2)):
    for i in range(x.shape[0]):
        p, q, r, s = [ti.Vector([x[i, j, k] for k in ti.static(range(3))]) for j in ti.static(range(4))]
        w = closest(p, q, r, s)
        y[i, 0], y[i, 1], y[i, 2] = w.u, w.v, w.distance
        y[i, 3], y[i, 4] = ti.cast(w.resolved, ti.f64), ti.cast(w.normal_valid, ti.f64)
        for k in ti.static(range(3)):
            y[i, k + 5], y[i, k + 8], y[i, k + 11] = w.first[k], w.second[k], w.normal[k]


def static_results(x):
    if not has_f64():
        pytest.skip("the segment example requires f64 arithmetic")
    x = np.array(x, "f")
    y = np.empty((len(x), 14), "d")
    static_batch(x, y)
    return y


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_interior_witness():
    rows = []
    expected = []
    for power, swap, flip_a, flip_b in product((-33, -16, 0, 27), range(2), range(2), range(2)):
        scale = 2.0**power
        # Skew directions, with parameters 1/4 and 3/4 in the original order.
        a = np.array([[-1, -2, 0.25], [3, 6, 0.25]])
        b = np.array([[-3, 3, 0], [1, -1, 0]])
        a, b = a[::-1] if flip_a else a, b[::-1] if flip_b else b
        uv = [0.75 if flip_a else 0.25, 0.25 if flip_b else 0.75]
        rows.append(np.vstack((b, a) if swap else (a, b)) * scale)
        expected.append([*(uv[::-1] if swap else uv), 0.25 * scale, 1.0, 1.0])
    y = static_results(rows)
    np.testing.assert_allclose(y[:, :5], expected, atol=0, rtol=1.0e-12)
    np.testing.assert_allclose(y[:, 5:8] - y[:, 8:11], y[:, 2:3] * y[:, 11:], atol=1.0e-12, rtol=1.0e-12)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_limits():
    z = [0, 0, 0]
    a = [2, 0, 0]
    eps = 2.0**-26
    x = [
        [z, z, z, z],
        [z, z, a, a],
        [z, a, [0.5, 1, 0], [0.5, 1, 0]],
        [z, a, [1, 0, 0], [3, 0, 0]],
        [z, a, [1, 1, 0], [4, 1, 0]],
        [z, a, [0, -eps, 0.125], [2, 3 * eps, 0.125]],
        [z, a, [3, -1, 0], [3, 3, 0]],
        [z, a, [2, 0, 0], [2, 1, 0]],
    ]
    y = static_results(x)
    assert np.all((0 <= y[:, :2]) & (y[:, :2] <= 1))
    np.testing.assert_allclose(y[:, 2], [0, 2, 1, 0, 1, 0.125, 1, 0], atol=1.0e-14)
    np.testing.assert_allclose(y[5, :2], [0.25, 0.25], atol=1.0e-12)
    assert np.all(y[:, 3] == 1)
    np.testing.assert_array_equal(y[:, 4], y[:, 2] > 0)
    for (p, q, r, s), row in zip(np.array(x), y):
        u, v, d = row[:3]
        np.testing.assert_allclose(np.linalg.norm((1 - u) * p + u * q - (1 - v) * r - v * s), d, atol=1.0e-14)
    assert static_results([[z, a, z, [np.nan, 0, 0]]])[0, 3] == 0


def trajectory(z):
    start = np.array([[-1, -2, 1], [3, 6, 1], [-3, 3, 0], [1, -1, 0]], "f")
    end = start.copy()
    end[:2, 2] = z
    return np.vstack((start, end))


def results(rows, h):
    if not has_f64():
        pytest.skip("the segment example requires f64 arithmetic")
    y = np.empty((len(rows), 14), "d")
    query(np.array(rows, "f"), np.broadcast_to(h, len(rows)).astype("f"), y)
    assert (y[:, 4] <= 32).all()
    return y


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_sweep_bracket_and_velocity():
    rows = []
    expected = []
    for power, swap, fa, fb in product((-32, -12, 0, 12), range(2), range(2), range(2)):
        ids = [fa, 1 - fa, 2 + fb, 3 - fb]
        if swap:
            ids = ids[2:] + ids[:2]
        x = trajectory(-0.75).reshape(2, 4, 3)[:, ids].copy()
        x[1] += [8.0, -1.0, 0.125]
        scale = 2.0**power
        rows.append(x.reshape(8, 3) * scale)
        uv = [0.75 if fa else 0.25, 0.25 if fb else 0.75]
        expected.append([*(uv[::-1] if swap else uv), 0.125 * scale])
    h = np.array(expected)[:, 2]
    y = results(rows, h)
    assert (y[:, 0] == CONTACT).all() and (y[:, 1] <= 0.5).all() and (y[:, 2] >= 0.5).all()
    assert (y[:, 2] - y[:, 1] <= 1.0e-6).all()
    np.testing.assert_allclose(y[:, 5:7], np.array(expected)[:, :2], rtol=1.0e-12)
    for row, radius, out in zip(rows, h, y):
        a, b = row.astype(float).reshape(2, 4, 3)
        u, v = out[5:7]
        w = np.array([1 - u, u, v - 1, -v])
        np.testing.assert_allclose(w @ (b - a), out[11:], atol=radius * 1.0e-12)
        gap = w @ (a + out[1] * (b - a))
        np.testing.assert_allclose(gap, out[3] * out[8:11], atol=radius * 1.0e-12)
        assert out[3] <= radius + 1.0e-8


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_zero_thickness_and_non_success():
    late = 2.0**-23
    y = results([trajectory(-late), trajectory(late), trajectory(0)], 0)
    np.testing.assert_array_equal(y[:, 0], [CONTACT, CLEAR, BAND])
    assert y[0, 1] <= 1 / (1 + late) <= y[0, 2]
    point = trajectory(-1.0)
    point[:2] = [0, 0, 1]
    point[4:6] = [0, 0, -1]
    line = point.copy()
    point[[2, 3, 6, 7]] = 0
    assert (results([point, line], 0.125)[:, 0] == CONTACT).all()
    assert results([point], 0.0)[0, 0] in (BAND, UNRESOLVED)
    graze = point.copy()
    graze[[0, 1, 4, 5], 0] = 0.125
    assert results([graze], 0.125)[0, 0] in (BAND, UNRESOLVED)
    assert results([trajectory(-1)], 2.0)[0, 0] == INITIAL
    assert results([trajectory(-1)], -1.0)[0, 0] == INVALID
    bad = point.copy()
    bad[1, 0] = np.inf
    assert results([bad], 0.0)[0, 0] == INVALID


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_sweep_graph_and_archive(tmp_path):
    if not has_f64():
        pytest.skip("the sweep example requires device f64 arithmetic")
    a, b = [trajectory(z)[None] for z in (-0.75, 0.25)]
    x, y = [ti.ndarray(ti.f32, a.shape) for _ in range(2)]
    x.from_numpy(a)
    y.from_numpy(b)
    h = ti.ndarray(ti.f32, 1)
    h.fill(0.125)
    out = ti.ndarray(ti.f64, (1, 14))

    def arg(name, dtype, n):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=n)

    builder = ti.graph.GraphBuilder()
    builder.dispatch(query, arg("x", ti.f32, 3), arg("h", ti.f32, 1), arg("out", ti.f64, 2))
    graph = builder.compile()
    for replay in (False, True):
        x.from_numpy(a)
        for buf, expected in [(x, CONTACT), (y, CLEAR), (x, CONTACT), (x, CLEAR)]:
            if buf is x and expected == CLEAR:
                x.from_numpy(b)
            if replay:
                graph.run(dict(x=buf, h=h, out=out))
            else:
                query(buf, h, out)
            assert out.to_numpy()[0, 0] == expected
    arch = ti.cfg.arch
    if arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("the Vulkan archive also requires 64-bit integer operations")
    module = (
        ti.aot.Module(caps=["spirv_has_float64", "spirv_has_int64"])
        if arch == ti.vulkan
        else ti.aot.Module(artifact_format="ptx" if arch == ti.cuda else "bc")
    )
    module.add_execution_plan("sweep", graph)
    dst = tmp_path / "sweep.tcm"
    module.archive(str(dst))
    with ti.aot.borrow_runtime() as rt, rt.load_module(str(dst)) as loaded:
        slots = dict(x=rt.ndarray("f32", a.shape), h=rt.ndarray("f32", 1), out=rt.ndarray("f64", (1, 14)))
        slots["h"].write(array.array("f", [0.125]))
        with loaded.prepare_execution("sweep", slots) as call:
            for data, state in [(a, CONTACT), (b, CLEAR), (a, CONTACT)]:
                slots["x"].write(array.array("f", data.ravel()))
                call()
                result = array.array("d", slots["out"].read())
                assert result[0] == state
                if state == CONTACT:
                    assert result[1] <= 0.5 <= result[2]


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_turning_segments():
    # Height above the y axis is (1/2 - t)/2, slope R*(t - 1/2).
    # At the closest pair both parameters are interior throughout.
    rows = []
    rates = (8.0, 16.0, 32.0)
    for r in rates:
        a = np.array([[-2, 0, 0.25 + r], [2, 0, 0.25 - r], [0, -1, 0], [0, 1, 0]], "f")
        rows.append(np.vstack((a, a * [1, 1, -1])))
    h = 2.0**-7
    for radius in (h, 0.0):
        y = results(rows, radius)
        for rate, w in zip(rates, y):
            t = 0.5 - radius / np.sqrt(0.25 - (rate * radius) ** 2)
            assert w[0] == CONTACT and w[1] <= t <= w[2]
            assert w[4] <= 32


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_input_precision_and_uncertain_bound():
    # A shared origin can cost the input a representable gap.
    small = trajectory(2.0**-19)
    world = small.astype(float)
    world[:, 2] += 256.0
    y = results([small, world.astype("f"), (world - [0, 0, 256]).astype("f")], 0.0)
    np.testing.assert_array_equal(y[:, 0], [CLEAR, BAND, CLEAR])

    # A tiny transverse speed with a large tangential extent may not
    # certify a strict interior witness even when the analytic root exists.
    large = trajectory(-0.75)
    large[:, :2] *= 2.0**45
    assert results([large], 0.125)[0, 0] in (UNRESOLVED, BAND)
