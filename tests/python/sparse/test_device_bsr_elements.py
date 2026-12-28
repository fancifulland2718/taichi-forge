"""Shared connectivity, storage contracts and failure propagation through the solve."""

from contextlib import ExitStack

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_elements as ex
from tests import test_utils


def pattern(a, extents):
    return dict(
        connectivity=a["nodes"], row_offsets=a["offsets"], columns=a["columns"], targets=a["targets"],
        pattern_status=a["built"], extent=extents[0], pattern_extent=extents[1],
    )


def assemble(a, extents):
    return dict(
        **pattern(a, extents), local_blocks=a["local_blocks"], local_loads=a["local_loads"],
        diagonal=a["diagonal"], loads=a["loads"], values=a["blocks"], rhs=a["rhs"],
        status=a["assembled"], active=a["active"],
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_element_bindings():
    a, extents = ex.buffers(*ex.CASES[0])
    for v in a.values():
        v.fill(7)
    before = {k: v.to_numpy().tobytes() for k, v in a.items()}
    for api in (ti.linalg, ti.graph.GraphBuilder()):
        with pytest.raises(ValueError):
            api.device_bsr_element_pattern(**dict(pattern(a, extents), targets=ti.ndarray(ti.i32, 14)))
        args = assemble(a, extents)
        for override, error in (
            (dict(rhs=a["loads"]), ValueError),
            (dict(connectivity=ti.Vector.ndarray(2, ti.f32, 3)), TypeError),
            (dict(local_blocks=ti.Matrix.ndarray(2, 2, ti.f32, 17)), ValueError),
            (dict(local_loads=ti.Vector.ndarray(2, ti.f64, 12)), TypeError),
            (dict(diagonal=ti.Matrix.ndarray(2, 3, ti.f32, 6)), ValueError),
            (dict(active=None), TypeError),
            (dict(upstream_status=a["active"]), ValueError),
            (dict(upstream_status=a["built"]), ValueError),
            (dict(pattern_extent=extents[0]), ValueError),
        ):
            with pytest.raises(error):
                api.device_bsr_batch_assemble(**dict(args, **override))
        assert before == {k: v.to_numpy().tobytes() for k, v in a.items()}
    ex.coordinates(a)
    ex.coefficients(a)
    a["source"].from_numpy(np.array([2, 0], np.int32))
    ti.linalg.device_bsr_element_pattern(**pattern(a, extents), upstream_status=a["request"])
    assert a["built"][0] == 5
    ti.linalg.device_bsr_element_pattern(**pattern(a, extents))
    ti.linalg.device_bsr_batch_assemble(**assemble(a, extents))
    assert a["assembled"].to_numpy().tolist() == [0, 0]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_shared_errors_and_empty_prefix():
    a, extents = ex.buffers(2, 2, 3, 7)
    ex.coordinates(a)
    ex.coefficients(a)
    with ExitStack() as stack:
        build, table = ex.compile_plan(a, extents, "build", stack)
        solve, frame = ex.compile_plan(a, extents, "solve", stack)

        def run(built, code, rebuild=True):
            if rebuild:
                build.submit(table).wait()
            assert a["built"][0] == built
            if built:
                assert a["unique"].to_numpy().tolist() == [0, 1]
                assert not a["offsets"].to_numpy().any()
                assert all((a[k].to_numpy() == -1).all() for k in ("columns", "targets"))
            solve.submit(frame).wait()
            assert a["assembled"].to_numpy().tolist() == [code]*2
            for k in ("status", "checked"):
                assert a[k].to_numpy().tolist() == [5 if code else 0]*2
            if code:
                for key in ("blocks", "rhs", "x", "residual", "reaction", "ax"):
                    assert not a[key].to_numpy().any()

        run(0, 0)
        assert a["unique"][0] == 7
        for key, pos, bad in (("targets", 0, 1), ("targets", 5, -1), ("targets", 3, 77),
                              ("offsets", 1, 999), ("columns", 1, 0), ("source", 0, 1)):
            old = a[key][pos]
            a[key][pos] = bad
            run(0, 2, False)
            a[key][pos] = old
        a["unique"][0] = 8
        run(0, 4, False)
        a["request"][0] = 4
        run(4, 5)
        a["request"][0] = 3
        for last, code in (([1, 1], 2), ([1, 3], 2), ([1, 2], 1)):
            a["nodes"][2] = last
            run(code, 5)
        a["request"][0] = 0
        run(0, 0)
        assert a["unique"].to_numpy().tolist() == [3, 0]
        assert a["columns"].to_numpy().tolist() == [0, 1, 2, -1, -1, -1, -1]
        np.testing.assert_array_equal(a["rhs"].to_numpy(), a["loads"].to_numpy())
        assert not a["blocks"].to_numpy().reshape(2, 7, 2, 2)[:, 3:].any()
        a["request"][0] = 2
        run(0, 0)
        assert a["unique"][0] == 7


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_slot_faults_and_recovery():
    a, extents = ex.buffers(*ex.CASES[0])
    ex.coordinates(a)
    ex.record(a, extents, "build")
    ex.coefficients(a)
    with ExitStack() as stack:
        solve, bound = ex.compile_plan(a, extents, "solve", stack)
        solve.submit(bound).wait()
        keys = ("blocks", "rhs", "x", "residual", "reaction", "ax")
        expected = {k: v.to_numpy() for k, v in a.items() if k in keys}

        def run(code):
            solve.submit(bound).wait()
            assert a["assembled"].to_numpy().tolist() == [code, 0]
            for key in ("status", "checked"):
                assert a[key].to_numpy().tolist() == [6 if code == 6 else (5 if code else 0), 0]
            for k in keys:
                first, other = np.split(a[k].to_numpy(), 2)
                want, stable = np.split(expected[k], 2)
                np.testing.assert_array_equal(stable, other)
                if code:
                    assert not first.any()
                else:
                    np.testing.assert_array_equal(want, first)

        for key, pos, value in (("local_blocks", (0, 0, 1), 1), ("diagonal", (0, 1, 0), -1),
                                ("loads", (1, 0), np.nan), ("local_loads", (3, 0), np.inf)):
            bad = a[key].to_numpy()
            bad[pos] = value
            a[key].from_numpy(bad)
            run(3)
            ex.coefficients(a)
        tiny = a["local_blocks"].to_numpy()
        tiny.view(np.uint32)[1, 0, 1] = 1
        a["local_blocks"].from_numpy(tiny)
        assert a["local_blocks"].to_numpy().view(np.uint32)[1, 0, 1] == 1
        run(3)
        ex.coefficients(a)
        for key, pos in (("diagonal", 0), ("local_blocks", 2)):
            huge = a[key].to_numpy()
            huge[pos, 0, 0] = np.finfo(np.float32).max
            a[key].from_numpy(huge)
        run(3)
        a["prior"][0] = 3
        run(5)
        a["active"][0] = 0
        run(6)
        ex.coefficients(a)
        run(0)
