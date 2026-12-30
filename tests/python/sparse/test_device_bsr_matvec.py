"""Block product validation, arithmetic order and failure recovery."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def buffers(p=2, q=2, rows=2, cols=3, capacity=3, dtype=ti.f32, transpose=False):
    return dict(
        row_offsets=ti.ndarray(ti.i32, rows + 1), column_indices=ti.ndarray(ti.i32, capacity),
        values=ti.Matrix.ndarray(p, q, dtype, capacity),
        x=ti.Vector.ndarray(p if transpose else q, dtype, rows if transpose else cols),
        out=ti.Vector.ndarray(q if transpose else p, dtype, cols if transpose else rows),
        status=ti.ndarray(ti.i32, 1), extent=ti.DeviceExtent(capacity),
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_layout():
    def physical_id(transpose=False, chained=False, **opts):
        args = buffers(transpose=transpose, **opts)
        if chained:
            args["upstream_status"] = ti.ndarray(ti.i32, 1)
        b = ti.graph.GraphBuilder()
        op = b.device_bsr_transpose_matvec if transpose else b.device_bsr_matvec
        return op(**args).freeze().baseline_recipe.planned_physical_id

    plans = [
        physical_id(), physical_id(transpose=True), physical_id(chained=True), physical_id(dtype=ti.f64),
        physical_id(rows=3), physical_id(cols=4), physical_id(capacity=4), physical_id(p=3), physical_id(q=3),
    ]
    assert len(set(plans)) == len(plans) and physical_id() == plans[0]
    a = buffers(cols=2)
    a["extent"].set(0)
    a["row_offsets"].fill(0)
    a["out"].fill(11)
    a["status"].fill(7)
    frozen = ti.graph.GraphBuilder().device_bsr_matvec(**a).freeze()
    with closing(frozen.compile()) as graph:
        bound = graph.bind({})
        for override, error in (
            (dict(values=ti.Vector.ndarray(4, ti.f32, 3)), TypeError),
            (dict(x=ti.Vector.ndarray(2, ti.f64, 2)), TypeError),
            (dict(out=ti.Vector.ndarray(3, ti.f32, 2)), ValueError),
            (dict(column_indices=ti.ndarray(ti.i32, 4)), ValueError),
            (dict(out=a["x"]), ValueError),
            (dict(upstream_status=a["status"]), ValueError),
            (dict(status=a["extent"].state), ValueError),
        ):
            with pytest.raises(error):
                ti.linalg.device_bsr_matvec(**dict(a, **override))
            with pytest.raises(error):
                ti.graph.GraphBuilder().device_bsr_matvec(**dict(a, **override)).compile()
            assert a["status"][0] == 7 and (a["out"].to_numpy() == 11).all()
        graph.submit(bound).wait()
        assert a["status"][0] == 0 and not a["out"].to_numpy().any()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.linalg.device_bsr_matvec(**a)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_block_arithmetic():
    # Unequal row and column counts. The third column and its NaN vector are idle.
    a = buffers()
    a["extent"].set(3)
    a["row_offsets"].from_numpy(np.array([0, 1, 3], np.int32))
    a["column_indices"].from_numpy(np.array([1, 0, 0], np.int32))
    a["x"].from_numpy(np.array([[1, 1], [2, 1], [np.nan, np.inf]], np.float32))
    with closing(ti.graph.GraphBuilder().device_bsr_matvec(**a).compile()) as graph:
        bound = graph.bind({})
        for last, code in (
            ([1, -(2**24)], 0),  # Round the block dot before adding it to the destination.
            ([np.inf, 0], 4), ([3e38, 3e38], 4), ([1, -(2**24)], 0),
        ):
            a["values"].from_numpy(np.array([[[1, 2], [3, 4]], [[2**24, 0], [1, 2]], [last, [3, 4]]], np.float32))
            for eager in (True, False):
                if eager:
                    ti.linalg.device_bsr_matvec(**a)
                else:
                    graph.submit(bound).wait()
                assert a["status"][0] == code
                expected = [[4, 10], [1, 10]] if code == 0 else np.zeros((2, 2))
                np.testing.assert_array_equal(a["out"].to_numpy(), expected)


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_block_affine_and_residual(dtype):
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            pytest.skip("Vulkan requires Float64 and Int64")
    a = buffers(p=2, q=3, rows=3, cols=2, dtype=dtype)
    scalar = np.float64 if dtype == ti.f64 else np.float32
    alpha = 1.0 + 2**-33 if dtype == ti.f64 else 1.25
    rhs = ti.Vector.ndarray(2, dtype, 3)
    a["extent"].set(3)
    a["row_offsets"].from_numpy(np.array([0, 2, 2, 3], np.int32))
    a["column_indices"].from_numpy(np.array([1, 1, 0], np.int32))
    data = np.arange(18, dtype=scalar).reshape(3, 2, 3)
    x = np.array([[1, 0, 1], [2, 1, -1]], scalar)
    a["x"].from_numpy(x)
    a["values"].from_numpy(data)
    ax = np.array([data[0] @ x[1] + data[1] @ x[1], [0, 0], data[2] @ x[0]], scalar)
    rhs.fill(4)
    for residual, beta in ((False, -0.5), (False, 0.0), (True, 0.0)):
        def record(ops):
            if residual:
                return ops.device_bsr_residual(**a, rhs=rhs)
            return ops.device_bsr_matvec(**a, alpha=alpha, beta=beta)

        with closing(record(ti.graph.GraphBuilder()).compile()) as graph:
            for eager in (True, False):
                for previous in (2, np.nan, -4):
                    a["out"].fill(previous)
                    if eager:
                        record(ti.linalg)
                    else:
                        graph.run({})
                    bad = beta != 0 and not np.isfinite(previous)
                    assert a["status"][0] == (4 if bad else 0)
                    expected = 4 - ax if residual else alpha * ax + (beta * previous if beta else 0)
                    np.testing.assert_array_equal(a["out"].to_numpy(), np.zeros_like(ax) if bad else expected)
    rhs.fill(np.inf)
    ti.linalg.device_bsr_residual(**a, rhs=rhs)
    assert a["status"][0] == 4 and not a["out"].to_numpy().any()
    data[0, 0, 0] = np.nan
    a["values"].from_numpy(data)
    ti.linalg.device_bsr_matvec(**a, alpha=0.0, beta=1.0)
    assert a["status"][0] == 4 and not a["out"].to_numpy().any()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_affine_and_residual_contract():
    a = buffers(cols=2)
    rhs = ti.Vector.ndarray(2, ti.f32, 2)
    a["out"].fill(13)
    a["status"].fill(7)
    for eager in (True, False):
        def build(method, **kwargs):
            owner = ti.linalg if eager else ti.graph.GraphBuilder()
            result = getattr(owner, method)(**a, **kwargs)
            if not eager:
                result.compile()

        for name, value, error in (("alpha", True, TypeError), ("alpha", np.inf, ValueError),
                                   ("beta", 1e-44, ValueError), ("beta", "1", TypeError)):
            with pytest.raises(error):
                build('device_bsr_matvec', **{name: value})
        for value, error in ((None, TypeError), (a["out"], ValueError), (a["x"], ValueError),
                             (ti.ndarray(ti.f32, 2), TypeError), (ti.Vector.ndarray(3, ti.f32, 2), ValueError),
                             (ti.Vector.ndarray(2, ti.f32, 3), ValueError), (ti.Vector.ndarray(2, ti.f64, 2), TypeError)):
            with pytest.raises(error):
                build('device_bsr_residual', rhs=value)
    assert a["status"][0] == 7 and (a["out"].to_numpy() == 13).all()
    plans = [ti.graph.GraphBuilder().device_bsr_matvec(**a, **kw).freeze().baseline_recipe.planned_physical_id
             for kw in ({}, {"alpha": 2}, {"beta": 2})]
    plans.append(ti.graph.GraphBuilder().device_bsr_residual(**a, rhs=rhs).freeze().baseline_recipe.planned_physical_id)
    assert len(set(plans)) == 4
