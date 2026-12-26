"""Check projected starts, active bounds, and guarded dynamic CSR solves."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _args(rows=2, cols=2, capacity=4, mu=1.0, atol=1e-5, warm=True):
    return dict(
        row_offsets=ti.ndarray(ti.i32, rows + 1),
        column_indices=ti.ndarray(ti.i32, capacity),
        values=ti.ndarray(ti.f32, capacity),
        b=ti.ndarray(ti.f32, rows),
        weights=ti.ndarray(ti.f32, rows),
        lower=ti.ndarray(ti.f32, cols),
        upper=ti.ndarray(ti.f32, cols),
        x=ti.ndarray(ti.f32, cols),
        gradient=ti.ndarray(ti.f32, cols),
        scale=ti.ndarray(ti.f32, cols),
        limit=ti.ndarray(ti.i32, 1),
        status=ti.ndarray(ti.i32, 1),
        iterations=ti.ndarray(ti.i32, 1),
        error=ti.ndarray(ti.f32, 1),
        extent=ti.DeviceExtent(capacity),
        initial=ti.ndarray(ti.f32, cols) if warm else None,
        mu=mu,
        atol=atol,
    )


def _check_candidate(frame, args, code):
    x = args["x"].to_numpy().astype(np.float64)
    g = args["gradient"].to_numpy()
    error = args["error"][0]
    steps = args["iterations"][0]
    assert 0 <= steps <= max(0, frame["limit"][0])
    if code >= 2:
        assert not x.any() and not g.any() and error == -1
        return
    lower, upper = frame["lower"], frame["upper"]
    assert np.all(lower <= x) and np.all(x <= upper)
    # Independent double-precision evaluation on the original repeated entries.
    expected = args["mu"] * x
    for r, (start, end) in enumerate(zip(frame["row_offsets"], frame["row_offsets"][1:])):
        columns = frame["column_indices"][start:end]
        values = frame["values"][start:end]
        residual = sum(a * x[j] for a, j in zip(values, columns)) - frame["b"][r]
        for a, j in zip(values, columns):
            expected[j] += frame["weights"][r] * residual * a
    np.testing.assert_allclose(g, expected, rtol=1e-5, atol=1e-6)
    violation = np.maximum(np.where(x > lower, expected, 0), np.where(x < upper, -expected, 0))
    assert abs(error - max(violation)) <= 2e-6
    if code == 0:
        assert 0 <= error <= args["atol"] and max(violation) <= args["atol"] + 2e-6
    else:
        assert steps == frame["limit"][0] and error > args["atol"]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_csr_box_least_squares():
    args = _args()
    first = dict(
        row_offsets=[0, 3, 4],
        column_indices=[1, 0, 1, 0],
        values=[0.25, 1, 0.75, -1],
        b=[3, 0],
        weights=[1, 0],
        state=[4, 0],
        lower=[0, 0],
        upper=[2, 2],
        initial=[0, 0],
        limit=[96],
    )
    both = dict(lower=[0.75, -1], upper=[0.75, -0.25])
    with closing(ti.graph.GraphBuilder().device_csr_box_least_squares(**args).compile()) as graph:
        bound = graph.bind({})
        for changes, code in (
            ({}, 0),
            (dict(initial=[1, 1], limit=[0]), 0),
            (dict(initial=[1, 1], upper=[0.5, 2], limit=[0]), 1),
            (dict(initial=[1, 1], upper=[0.5, 2], limit=[1]), 1),
            (dict(initial=[1, 1], upper=[0.5, 2]), 0),
            (dict(initial=[2, 2], lower=[1.5, 0]), 0),
            (dict(**both, initial=[-1, 0]), 0),
            (dict(lower=[0.75, -1], upper=[0.75, -1], limit=[0]), 0),
            (dict(**both, weights=[0, 0], initial=[1, -0.5]), 0),
            (dict(**both, state=[0, 0], row_offsets=[0, 0, 0], limit=[0]), 0),
            (
                dict(
                    state=[2, 0],
                    row_offsets=[0, 1, 2],
                    column_indices=[0, 1, -1, 2],
                    values=[1.5, 0.5, np.nan, np.inf],
                    weights=[0.5, 2],
                    b=[0.25, 2],
                ),
                0,
            ),
            (dict(limit=[-1]), 2),
            (dict(lower=[2.5, 0]), 2),
            (dict(lower=[np.nan, 0]), 2),
            (dict(upper=[np.inf, 2]), 2),
            (dict(initial=[-np.inf, 0]), 2),
            (dict(row_offsets=[0, 5, 4]), 2),
            (dict(column_indices=[1, 0, 1, -1]), 2),
            (dict(column_indices=[1, 0, 1, 2]), 2),
            (dict(weights=[1, -1]), 2),
            (dict(weights=[1, np.nan]), 2),
            (dict(b=[1, np.nan]), 2),
            (dict(values=[1, 1, 1, np.nan]), 2),
            (dict(state=[-1, 0]), 4),
            (dict(state=[5, 0]), 4),
            (dict(state=[4, 1]), 4),
            (dict(values=[1, 1e25, 1, 1]), 3),
            # The free gradient is 1. An f32 step of 1/(8192^2 + 1) rounds
            # away at x=1. A zero displacement must not be accepted.
            (
                dict(
                    state=[1, 0],
                    row_offsets=[0, 1, 1],
                    column_indices=[0] * 4,
                    values=[8192, 0, 0, 0],
                    b=[8192, 0],
                    initial=[1, 0],
                ),
                3,
            ),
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
                for key in ("x", "gradient", "scale", "status", "iterations", "error"):
                    args[key].fill(77)
                if eager:
                    ti.linalg.device_csr_box_least_squares(**args)
                else:
                    graph.submit(bound).wait()
                assert args["status"][0] == code, changes
                _check_candidate(frame, args, code)
                for buf, host in inputs:
                    np.testing.assert_array_equal(buf.to_numpy(), host)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_csr_box_least_squares_contract():
    args = _args(2, 2, 2)
    for solve in (ti.linalg.device_csr_box_least_squares, ti.graph.GraphBuilder().device_csr_box_least_squares):
        for override in (
            dict(lower=args["upper"]),
            dict(upper=args["initial"]),
            dict(initial=args["x"]),
            dict(gradient=args["lower"]),
            dict(lower=args["values"]),
            dict(column_indices=args["extent"].state),
            dict(x=args["values"]),
            dict(x=args["gradient"]),
            dict(scale=args["gradient"]),
            dict(scale=args["weights"]),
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
    for change in ({}, dict(rows=4), dict(cols=3), dict(capacity=6), dict(mu=2), dict(atol=1e-4), dict(warm=False)):
        with closing(ti.graph.GraphBuilder().device_csr_box_least_squares(**_args(**change)).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 7
    frozen = ti.graph.GraphBuilder().device_csr_box_least_squares(**args).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.linalg.device_csr_box_least_squares(**args)
