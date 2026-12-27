"""Device box fits from direct local CSR with protected active ranges."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload
from tests import test_utils


def buffers(slots=2, rows=3, cols=4, capacity=5, dtype=ti.f32):
    indices = dict(
        shapes=2, states=2, row_offsets=rows + 1, column_indices=capacity, limit=1, iterations=1, status=1,
    )
    vectors = dict(values=capacity, b=rows, weights=rows, x=cols, gradient=cols, scale=cols,
                   lower=cols, upper=cols, error=1)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * n) for k, n in vectors.items()})
    return a


def problem(slots):
    # Unsorted repeated columns. Ignore the zero-weight row only after validation.
    a = buffers(slots)
    upload(a, dict(
        shapes=[2, 3] * slots, states=[4, 0] * slots, row_offsets=[0, 3, 4, -1] * slots,
        column_indices=[2, 0, 2, 1, -1] * slots, values=[1, 1, 1, 1, math.inf] * slots,
        weights=[1, 0, -1] * slots, b=[6, 8, math.inf] * slots, limit=[2] * slots,
        lower=[0, 1, 0, math.inf] * slots, upper=[0.5, 1, 2, -math.inf] * slots,
    ))
    return a


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_direct_csr_and_bounds():
    a = problem(2)
    a["initial"] = ti.ndarray(ti.f32, 8)
    upload(a, dict(initial=[-1, -2, 0, math.inf] * 2))
    for key, index, bad, code in (
        ("column_indices", 3, 3, 2),
        ("row_offsets", 1, 2**31 - 1, 2),
        ("row_offsets", 2, 3, 2),
        ("states", 0, 6, 4),
        ("states", 1, 1, 4),
        ("shapes", 0, 0, 2),
        ("shapes", 0, 4, 2),
        ("shapes", 1, -1, 2),
        ("shapes", 1, 2**31 - 1, 2),
        ("values", 3, math.inf, 2),
        ("b", 1, math.inf, 2),
        ("weights", 1, -1, 2),
        ("limit", 0, -1, 2),
        ("lower", 0, 1, 2),
        ("lower", 1, -math.inf, 2),
        ("upper", 1, math.nan, 2),
        ("initial", 1, math.inf, 2),
        ("initial", 0, math.nan, 2),
        ("limit", 0, 2, 0),
    ):
        original = a[key][index]
        a[key][index] = bad
        ti.linalg.device_csr_batch_box_least_squares(**a, mu=1)
        assert a["status"].to_numpy().tolist() == [code, 0], (key, index, bad)
        assert a["error"].to_numpy().tolist() == [-1 if code else 0, 0]
        for name, expected in (("x", [0.5, 1, 2, 0]), ("gradient", [-1, 1, -1, 0])):
            first = [0] * 4 if code else expected
            np.testing.assert_array_equal(a[name].to_numpy(), first + expected)
        a[key][index] = original

    # Free gradient 1 at x=1, but subtracting 1/(8192**2+1) rounds back to 1.
    for key, values in dict(
        states=[1, 0], row_offsets=[0, 1, 1], column_indices=[0], values=[8192],
        b=[8192], initial=[1], upper=[2],
    ).items():
        for i, value in enumerate(values):
            a[key][i] = value
    ti.linalg.device_csr_batch_box_least_squares(**a, mu=1)
    assert a["status"].to_numpy().tolist() == [3, 0]
    assert a["error"].to_numpy().tolist() == [-1, 0]
    assert a["iterations"].to_numpy().tolist() == [1, 2]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_one_box_dispatch():
    for slots in (1, 257):
        a = problem(slots)
        builder = ti.graph.GraphBuilder().device_csr_batch_box_least_squares(**a, mu=1)
        with closing(builder.compile()) as graph:
            node, = graph._spec.nodes
            assert node.executable.backend_command_plan.command_count == 1
            graph.submit(graph.bind({})).wait()
            np.testing.assert_array_equal(a["status"].to_numpy(), [0] * slots)
            np.testing.assert_array_equal(a["iterations"].to_numpy(), [2] * slots)
            np.testing.assert_array_equal(a["x"].to_numpy(), [0.5, 1, 2, 0] * slots)
            np.testing.assert_array_equal(a["gradient"].to_numpy(), [-1, 1, -1, 0] * slots)
            np.testing.assert_array_equal(a["error"].to_numpy(), [0] * slots)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_storage_and_plan_identity():
    a = buffers(dtype=ti.f64)
    a["status"].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        op = owner.device_csr_batch_box_least_squares
        for change in (dict(weights=a["b"]), dict(scale=a["x"]), dict(shapes=a["states"]),
                       dict(upstream_status=a["status"]), dict(initial=a["x"]), dict(error=a["lower"]),
                       dict(lower=a["upper"])):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(a, **change), mu=1)
        for key in ("shapes", "states", "row_offsets", "scale", "lower", "upper", "error", "limit"):
            with pytest.raises(ValueError):
                op(**dict(a, **{key: ti.ndarray(a[key].dtype, 3)}), mu=1)
        for key in ("shapes", "states", "lower", "upper", "scale", "error", "initial"):
            with pytest.raises(TypeError):
                op(**dict(a, **{key: ti.ndarray(ti.f32, 8)}), mu=1)
        with pytest.raises(ValueError):
            op(**a, mu=1, initial=ti.ndarray(ti.f64, 7))
        for key in ("mu", "atol"):
            for bad in (0, -1, math.nan, math.inf, True, 2**2000):
                with pytest.raises((TypeError, ValueError), match=key):
                    op(**a, **{"mu": 1, key: bad})
        for key, size in (("scale", 2**28), ("values", 2**28), ("row_offsets", 2**29)):
            shape = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    op(**a, mu=1)
            finally:
                a[key].shape = shape

    ids = set()
    for args in (
        dict(a, mu=1, atol=1), dict(a, mu=1 + 2**-33, atol=1), dict(a, mu=1, atol=1 + 2**-33),
        dict(a, mu=1, atol=1, upstream_status=ti.ndarray(ti.i32, 2)),
        dict(a, mu=1, atol=1, initial=ti.ndarray(ti.f64, 8)),
        *(dict(buffers(**change), mu=1, atol=1) for change in (
            {}, dict(slots=1), dict(rows=2), dict(cols=3), dict(capacity=4),
        )),
    ):
        with closing(ti.graph.GraphBuilder().device_csr_batch_box_least_squares(**args).compile()) as graph:
            ids.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(ids) == 10
    assert a["status"].to_numpy().tolist() == [42, 42]
