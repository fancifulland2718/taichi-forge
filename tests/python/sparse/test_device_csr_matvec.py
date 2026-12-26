"""Fixed buffers, changing sparse rows, and forward/transpose error propagation."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _args(rows=3, cols=4, capacity=7, transpose=False, chained=False):
    return dict(
        row_offsets=ti.ndarray(ti.i32, rows + 1),
        column_indices=ti.ndarray(ti.i32, capacity),
        values=ti.ndarray(ti.f32, capacity),
        x=ti.ndarray(ti.f32, rows if transpose else cols),
        out=ti.ndarray(ti.f32, cols if transpose else rows),
        status=ti.ndarray(ti.i32, 1),
        extent=ti.DeviceExtent(capacity),
        upstream_status=ti.ndarray(ti.i32, 1) if chained else None,
    )


def _product(owner, transpose):
    return owner.device_csr_transpose_matvec if transpose else owner.device_csr_matvec


def _reference(offsets, indices, values, x, transpose):
    result = np.zeros(4 if transpose else 3, np.float64)
    for row, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        for i in range(begin, end):
            src, dst = (row, indices[i]) if transpose else (indices[i], row)
            result[dst] += float(values[i]) * float(x[src])
    return result


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_matvec():
    for transpose in (False, True):
        args = _args(transpose=transpose)
        rows = [0, 3, 3, 7]
        cols = [2, 0, 2, 3, 1, 2, 2]
        values = [0.25, -1, 0.75, 1, 1, -0.5, -1.5]
        x = [1, 2, 4] if transpose else [1, 2, 4, 8]
        valid = ([7, 0], rows, cols, values, x, 0)
        hi = 2**31 - 1
        with closing(_product(ti.graph.GraphBuilder(), transpose)(**args).compile()) as graph:
            bound = graph.bind({})
            for state, offsets, indices, coeffs, vector, error in (
                valid,
                ([3, 0], [0, 0, 1, 3], [3, 3, 0, -1, hi, -1, 4], [0.3, -0.7, 1.1] + [np.nan] * 4, [1.3] * len(x), 0),
                ([0, 0], [0] * 4, [-1] * 7, [np.inf] * 7, x, 0),
                ([-1, 0], rows, cols, values, x, 1),
                ([8, 0], [0, 3, 3, 8], cols, values, x, 1),
                ([7, -1], rows, cols, values, x, 1),
                ([7, 0], [1, 3, 3, 7], cols, values, x, 2),
                ([7, 0], [0, 2, -1, 7], cols, values, x, 2),
                ([7, 0], [0, 6, 3, 7], cols, values, x, 2),
                ([7, 0], [0, hi, 3, 7], cols, values, x, 2),
                ([6, 0], rows, cols, values, x, 2),
                ([7, 0], rows, [-1] + cols[1:], values, x, 3),
                ([7, 0], rows, cols[:-1] + [4], values, x, 3),
                ([7, 0], rows, cols[:-1] + [hi], values, x, 3),
                ([7, 0], rows, cols, values[:-1] + [np.nan], x, 4),
                ([7, 0], rows, cols, values, x[:-1] + [-np.inf], 4),
                ([7, 0], rows, cols, values[:-1] + [3e38], x, 4),
                ([7, 0], rows, cols, [2e38, 0, 2e38, 0, 0, 0, 0], [1] * len(x), 4),
                valid,
            ):
                inputs = [
                    (args["extent"].state, state),
                    (args["row_offsets"], offsets),
                    (args["column_indices"], indices),
                    (args["x"], vector),
                    (args["values"], coeffs),
                ]
                for buf, items in inputs:
                    buf.from_numpy(np.array(items, np.int32 if buf.dtype == ti.i32 else np.float32))
                for eager in (True, False):
                    args["out"].fill(77)
                    args["status"].fill(77)
                    if eager:
                        _product(ti.linalg, transpose)(**args)
                    else:
                        graph.submit(bound).wait()
                    assert args["status"].to_numpy().tolist() == [error]
                    actual = args["out"].to_numpy()
                    if error:
                        assert (actual == 0).all()
                    else:
                        expected = _reference(offsets, indices, coeffs, vector, transpose)
                        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
                    for buf, items in inputs:
                        np.testing.assert_array_equal(
                            buf.to_numpy(), np.asarray(items, np.int32 if buf.dtype == ti.i32 else np.float32)
                        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_chained_status():
    for transpose in (False, True):
        args = _args(rows=1, cols=1, capacity=1, transpose=transpose, chained=True)
        args["extent"].set(1)
        args["row_offsets"].from_numpy(np.array([0, 1], np.int32))
        args["column_indices"].fill(0)
        args["x"].fill(3)
        args["values"].fill(2)
        with closing(_product(ti.graph.GraphBuilder(), transpose)(**args).compile()) as graph:
            bound = graph.bind({})
            for code in (0, -1, 4, 0):
                args["upstream_status"].fill(code)
                graph.submit(bound).wait()
                assert args["upstream_status"][0] == code
                assert args["status"][0] == (5 if code else 0)
                assert args["out"][0] == (0 if code else 6)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_csr_matvec_contract():
    args = _args(rows=2, cols=2, capacity=2, chained=True)
    for transpose in (False, True):
        for owner in (ti.linalg, ti.graph.GraphBuilder()):
            op = _product(owner, transpose)
            for override in (
                dict(column_indices=args["extent"].state),
                dict(x=args["out"]),
                dict(out=args["values"]),
                dict(upstream_status=args["status"]),
            ):
                with pytest.raises(ValueError, match="alias"):
                    op(**dict(args, **override))
            for name in ("x", "out", "values", "row_offsets", "column_indices", "status", "upstream_status"):
                with pytest.raises(TypeError, match="one-dimensional"):
                    op(**dict(args, **{name: ti.ndarray(ti.u32, 2)}))
            for override in (
                dict(row_offsets=ti.ndarray(ti.i32, 4)),
                dict(values=ti.ndarray(ti.f32, 3)),
                dict(column_indices=ti.ndarray(ti.i32, 3)),
                dict(status=ti.ndarray(ti.i32, 2)),
                dict(upstream_status=ti.ndarray(ti.i32, 2)),
                dict(extent=ti.DeviceExtent(1)),
            ):
                with pytest.raises(ValueError, match="row|capacity|length"):
                    op(**dict(args, **override))
            with pytest.raises(TypeError, match="DeviceExtent"):
                op(**dict(args, extent=args["extent"].state))
            with pytest.raises(TypeError, match="one-dimensional"):
                op(**dict(args, values=ti.ndarray(ti.f32, (2, 1))))
            with pytest.raises(TypeError, match="f32"):
                op(**dict(args, values=ti.ndarray(ti.f64, 2)))
    plans = set()
    for shape in ((2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 2, 3), (2, 2, 2, True), (2, 2, 2, False, True)):
        op = _product(ti.graph.GraphBuilder(), len(shape) > 3 and shape[3])
        with closing(op(**_args(*shape)).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 6
    frozen = ti.graph.GraphBuilder().device_csr_matvec(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.linalg.device_csr_transpose_matvec(**args)
