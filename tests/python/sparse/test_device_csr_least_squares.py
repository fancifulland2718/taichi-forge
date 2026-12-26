"""Direct weighted least squares with mutable device inputs and fixed storage."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _args(rows=3, cols=2, capacity=5, mu=0.5, atol=1e-5):
    return dict(
        row_offsets=ti.ndarray(ti.i32, rows + 1),
        column_indices=ti.ndarray(ti.i32, capacity),
        values=ti.ndarray(ti.f32, capacity),
        b=ti.ndarray(ti.f32, rows),
        weights=ti.ndarray(ti.f32, rows),
        x=ti.ndarray(ti.f32, cols),
        gradient=ti.ndarray(ti.f32, cols),
        direction=ti.ndarray(ti.f32, cols),
        limit=ti.ndarray(ti.i32, 1),
        status=ti.ndarray(ti.i32, 1),
        iterations=ti.ndarray(ti.i32, 1),
        extent=ti.DeviceExtent(capacity),
        mu=mu,
        atol=atol,
    )


def _reference(frame, x, mu):
    # Tiny independent double-precision oracle. Sum duplicates before applying
    # the two-column matrix and solve the augmented rectangular problem.
    matrix = np.zeros((3, 2))
    for row, (start, end) in enumerate(zip(frame["row_offsets"], frame["row_offsets"][1:])):
        for i in range(start, end):
            matrix[row, frame["column_indices"][i]] += frame["values"][i]
    weights = np.asarray(frame["weights"], np.float64)
    b = np.asarray(frame["b"], np.float64)
    augmented = np.vstack((np.sqrt(weights)[:, None] * matrix, np.sqrt(mu) * np.eye(2)))
    target = np.concatenate((np.sqrt(weights) * b, np.zeros(2)))
    expected = np.linalg.lstsq(augmented, target, rcond=None)[0]
    return expected, matrix.T @ (weights * (matrix @ x - b)) + mu * x


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_least_squares():
    args = _args()
    first = dict(
        row_offsets=[0, 3, 4, 5],
        column_indices=[1, 0, 1, 0, 1],
        values=[1, 1, -0.5, -0.25, 0.75],
        b=[1, -2, 3],
        weights=[2, 1, 0.5],
        state=[5, 0],
        limit=[12],
    )
    rank_one = dict(column_indices=[0] * 5, values=[1, 1, -1, 0.5, 0.5])
    disabled = dict(weights=[0, 1, 1])
    hi = 2**31 - 1
    with closing(ti.graph.GraphBuilder().device_csr_least_squares(**args).compile()) as graph:
        bound = graph.bind({})
        for changes, code in (
            ({}, 0),
            (rank_one, 0),
            (dict(b=[-1, 0.75, 0.5], weights=[0.25, 2, 0]), 0),
            (dict(weights=[0, 0, 0], limit=[0]), 0),
            (dict(state=[0, 0], row_offsets=[0] * 4, limit=[0]), 0),
            (
                dict(
                    state=[2, 0],
                    row_offsets=[0, 0, 1, 2],
                    column_indices=[0, 1, -1, hi, 2],
                    values=[1, 0.5, np.nan, np.inf, 0],
                ),
                0,
            ),
            (dict(limit=[0]), 1),
            (dict(limit=[1]), 1),
            (dict(limit=[-1]), 2),
            (dict(state=[5, -1]), 4),
            (dict(state=[-1, 0]), 4),
            (dict(state=[6, 0], row_offsets=[0, 3, 4, 6]), 4),
            (dict(row_offsets=[1, 3, 4, 5]), 2),
            (dict(row_offsets=[0, 3, 2, 5]), 2),
            (dict(row_offsets=[0, hi, 4, 5]), 2),
            (dict(row_offsets=[0, 2, 3, 4]), 2),
            (dict(**disabled, column_indices=[-1, 0, 1, 0, 1]), 2),
            (dict(**disabled, column_indices=[2, 0, 1, 0, 1]), 2),
            (dict(**disabled, values=[np.nan, 1, 1, 1, 1]), 2),
            (dict(**disabled, b=[np.inf, 2, 3]), 2),
            (dict(weights=[-0.25, 1, 1]), 2),
            (dict(weights=[np.inf, 1, 1]), 2),
            (dict(weights=[1, 1, np.nan]), 2),
            (dict(b=[3e38, 2, 3]), 3),
            (dict(b=[1e25, 2, 3]), 3),
            ({}, 0),
        ):
            frame = dict(first, **changes)
            inputs = []
            for name, items in frame.items():
                buf = args["extent"].state if name == "state" else args[name]
                host = np.asarray(items, np.float32 if buf.dtype == ti.f32 else np.int32)
                inputs.append((buf, host))
                buf.from_numpy(host)
            for eager in (True, False):
                for key in ("x", "gradient", "direction", "status", "iterations"):
                    args[key].fill(77)
                if eager:
                    ti.linalg.device_csr_least_squares(**args)
                else:
                    graph.submit(bound).wait()
                assert args["status"][0] == code, changes
                steps = args["iterations"][0]
                assert 0 <= steps <= max(frame["limit"][0], 0)
                x, g = args["x"].to_numpy(), args["gradient"].to_numpy()
                if code >= 2:
                    assert not x.any() and not g.any()
                else:
                    expected, true_g = _reference(frame, x, args["mu"])
                    np.testing.assert_allclose(g, true_g, rtol=1e-5, atol=1e-5)
                    if code == 0:
                        np.testing.assert_allclose(x, expected, rtol=1e-5, atol=1e-5)
                        assert max(abs(g)) <= args["atol"] and max(abs(true_g)) <= args["atol"]
                    else:
                        assert steps == frame["limit"][0]
                        assert max(abs(true_g)) > args["atol"]
                for buf, host in inputs:
                    np.testing.assert_array_equal(buf.to_numpy(), host)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_csr_least_squares_contract():
    args = _args(2, 2, 2)
    for solve in (ti.linalg.device_csr_least_squares, ti.graph.GraphBuilder().device_csr_least_squares):
        for override in (
            dict(column_indices=args["extent"].state),
            dict(x=args["values"]),
            dict(x=args["gradient"]),
            dict(direction=args["gradient"]),
            dict(direction=args["weights"]),
            dict(b=args["weights"]),
            dict(limit=args["status"]),
            dict(iterations=args["status"]),
        ):
            with pytest.raises(ValueError, match="alias"):
                solve(**dict(args, **override))
        for name in ("mu", "atol"):
            for value in (0, -1, 1e-50, 1e40, np.inf, np.nan):
                with pytest.raises(ValueError, match=name):
                    solve(**dict(args, **{name: value}))
            for value in (True, "1"):
                with pytest.raises(TypeError, match=name):
                    solve(**dict(args, **{name: value}))
        for name in args.keys() - {"extent", "mu", "atol"}:
            with pytest.raises(TypeError, match="one-dimensional"):
                solve(**dict(args, **{name: ti.ndarray(ti.u32, 2)}))
            with pytest.raises(ValueError, match="capacity|row|column|length"):
                solve(**dict(args, **{name: ti.ndarray(args[name].dtype, 4)}))
        with pytest.raises(TypeError, match="DeviceExtent"):
            solve(**dict(args, extent=args["extent"].state))
        with pytest.raises(ValueError, match="capacity"):
            solve(**dict(args, extent=ti.DeviceExtent(3)))
        with pytest.raises(TypeError, match="one-dimensional"):
            solve(**dict(args, x=ti.ndarray(ti.f32, (2, 1))))
        with pytest.raises(TypeError, match="f32"):
            solve(**dict(args, weights=ti.ndarray(ti.f64, 2)))
    plans = set()
    for change in ({}, dict(rows=4), dict(cols=3), dict(capacity=6), dict(mu=1), dict(atol=1e-4)):
        with closing(ti.graph.GraphBuilder().device_csr_least_squares(**_args(**change)).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 6
    frozen = ti.graph.GraphBuilder().device_csr_least_squares(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.linalg.device_csr_least_squares(**args)
