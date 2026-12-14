import array
from itertools import permutations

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
    query,
)
from taichi_forge.geometry._core.capabilities import has_f64

from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]
PLATE = np.array([[-2, -1, 0], [2, -1, 0], [0, 2, 0]], "f")


def inputs(start, end, face=PLATE, shift=(0.0, 0.0, 0.0)):
    return np.vstack((start, face, np.vstack((end, face)) + shift)).astype("f")


def run(rows, h):
    if not has_f64():
        pytest.skip("the sweep example requires device f64 arithmetic")
    out = np.empty((len(rows), 8), "d")
    query(np.array(rows, "f"), np.broadcast_to(h, len(rows)).astype("f"), out)
    assert (out[:, 4] <= 32).all()
    return out


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_late_crossing():
    # An endpoint-only test misses the contact. The interval is shorter
    # than the normalized time tolerance even at zero thickness.
    z = 2.0**-22
    rows = []
    for order in permutations(range(3)):
        for dx in (0.0, 1.5, 16.0):
            for end in (-z, z):
                rows.append(inputs([0.125, 0, 0.75], [0.125, 0, end], PLATE[list(order)], [dx, -0.25, 0.125]))
    for h in (0.0, 2.0**-25):
        out = run(rows, h)
        assert np.all(out[::2, 0] == CONTACT) and np.all(out[1::2, 0] == CLEAR)
        t = (0.75 - h) / (0.75 + z)
        assert (out[::2, 1] <= t).all() and (out[::2, 2] >= t).all()
        assert (out[::2, 2] - out[::2, 1] <= 1.0e-6).all()
        for x, row in zip(rows[::2], out[::2]):
            a, b = x.astype(float).reshape(2, 4, 3)
            p = a + row[1] * (b - a)
            w = row[5:]
            assert min(w) >= 0 and abs(w.sum() - 1) < 1e-12
            d = np.linalg.norm(p[0] - w @ p[1:])
            assert abs(d - row[3]) < 1.0e-12 and d <= h + 1.0e-8


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_separation_witness_and_ambiguity():
    line = np.array([[-1, 0, 0], [1, 0, 0], [0.5, 0, 0]], "f")
    collapsed = np.zeros_like(line)
    h = 0.0625
    rows = [
        inputs([0, 0, 0.25], [0, 0, 0.25]),
        inputs([0.25, 0, 0], [0.25, 0, 1]),
        inputs([0, 0, 0.25], [0, 0, h]),
        inputs([-1, h, 0], [1, h, 0], collapsed),
        inputs([-1, h + 2.0**-24, 0], [1, h + 2.0**-24, 0], collapsed),
        inputs([0, 0.5, 0], [0, -0.375, 0], line),
        inputs([0, 0, -0.375], [0, 0, 0.5]),
        inputs([0, 0, h], [0, 0, h]),
        inputs([np.inf, 0, 0], [0, 0, 0]),
        inputs([0, 0, 0], [np.nan, 0, 0]),
        inputs([0, 0, 0.125], [0, 0, 0.125 - 2.0**-26]),
    ]
    out = run(rows, h)
    np.testing.assert_array_equal(
        out[:, 0], [CLEAR, INITIAL, BAND, BAND, CLEAR, CONTACT, CONTACT, BAND, INVALID, INVALID, CLEAR]
    )
    assert out[5, 1] <= 0.5 <= out[5, 2]
    assert out[6, 1] <= (0.375 - h) / 0.875 <= out[6, 2]
    assert run(rows[:1], -h)[0, 0] == INVALID
    # Operand uncertainty exceeds the normal gap. A definite miss is unsafe.
    large = inputs([0, 0, 0.5], [0, 0, -0.5], PLATE * 2.0**44)
    assert run([large], h)[0, 0] == UNRESOLVED
    # Quantization erases this small positive gap before any query arithmetic.
    world = inputs([0, 0, h + 2.0**-24], [0, 0, h + 2.0**-24])
    world[:, 2] += 128.0
    assert run([world], h)[0, 0] == BAND


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_sweep_graph_and_archive(tmp_path):
    if not has_f64():
        pytest.skip("the sweep example requires device f64 arithmetic")
    a, b = [inputs([0, 0, 0.5], [0, 0, z])[None] for z in (-0.375, 0.125)]
    x, y = [ti.ndarray(ti.f32, a.shape) for _ in range(2)]
    x.from_numpy(a)
    y.from_numpy(b)
    h = ti.ndarray(ti.f32, 1)
    h.fill(0.0625)
    out = ti.ndarray(ti.f64, (1, 8))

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
        slots = dict(x=rt.ndarray("f32", a.shape), h=rt.ndarray("f32", 1), out=rt.ndarray("f64", (1, 8)))
        slots["h"].write(array.array("f", [0.0625]))
        with loaded.prepare_execution("sweep", slots) as call:
            for data, state in [(a, CONTACT), (b, CLEAR), (a, CONTACT)]:
                slots["x"].write(array.array("f", data.ravel()))
                call()
                result = array.array("d", slots["out"].read())
                assert result[0] == state
                if state == CONTACT:
                    assert result[1] <= 0.5 <= result[2]


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_turning_plane():
    # The moving vertices lie on z = rate*(t-.5)*x. Until first contact
    # the projection is interior and d = (.5-t)/2 / hypot(1,rate*(t-.5)).
    rows = []
    for rate in (8.0, 16.0, 32.0):
        frame = np.array([[0, 0, 0.25], [-1, -1, rate / 2], [1, -1, -rate / 2], [0, 2, 0]], "f")
        rows.append(np.vstack((frame, frame * [1, 1, -1])))
    h = 2.0**-7
    out = run(rows, h)
    np.testing.assert_array_equal(out[:, 0], CONTACT)
    for rate, row in zip((8.0, 16.0, 32.0), out):
        root = 0.5 - h / np.sqrt(0.25 - (rate * h) ** 2)
        assert row[1] <= root <= row[2]
    zero = run(rows, 0.0)
    assert np.all(zero[:, 0] == CONTACT) and np.all(zero[:, 1] <= 0.5) and np.all(zero[:, 2] >= 0.5)
