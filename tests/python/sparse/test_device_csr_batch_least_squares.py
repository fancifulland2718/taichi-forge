"""Rectangular CSR bounds, degree-of-freedom isolation and weighted optimality."""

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
    vectors = dict(values=capacity, b=rows, weights=rows, x=cols, gradient=cols, direction=cols)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * n) for k, n in vectors.items()})
    return a


def products(a, slots):
    args = {k: a[k] for k in ("shapes", "states", "row_offsets", "column_indices", "values")}
    v, u = ti.ndarray(ti.f32, slots * 4), ti.ndarray(ti.f32, slots * 3)
    upload(dict(v=v, u=u), dict(v=[1, 2, 4, math.inf] * slots, u=[3, 7, math.inf] * slots))
    return (
        dict(args, x=v, out=ti.ndarray(ti.f32, slots * 3), status=ti.ndarray(ti.i32, slots)),
        dict(args, x=u, out=ti.ndarray(ti.f32, slots * 4), status=ti.ndarray(ti.i32, slots), transpose=True),
    )


def problem(slots):
    # Unsorted repeated columns in row zero. Row one has zero weight.
    a = buffers(slots)
    upload(a, dict(
        shapes=[2, 3] * slots, states=[4, 0] * slots, row_offsets=[0, 3, 4, -1] * slots,
        column_indices=[2, 0, 2, 1, -1] * slots, values=[1, 1, 1, 1, math.inf] * slots,
        weights=[1, 0, -1] * slots, b=[6, 8, math.inf] * slots, limit=[1] * slots,
    ))
    return a, *products(a, slots)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_direct_csr_and_local_bounds():
    a, forward, adjoint = problem(2)
    for key, index, bad, product, solve in (
        ("column_indices", 3, 3, 2, 2),  # Valid storage index, outside n, zero-weight row.
        ("column_indices", 0, 2**31 - 1, 2, 2),
        ("row_offsets", 1, 2**31 - 1, 2, 2),
        ("row_offsets", 2, 3, 2, 2),
        ("states", 0, 6, 4, 4),
        ("states", 1, 1, 4, 4),
        ("shapes", 0, 0, 2, 2),
        ("shapes", 0, 4, 2, 2),
        ("shapes", 1, -1, 2, 2),
        ("shapes", 1, 2**31 - 1, 2, 2),
        ("values", 3, math.inf, 2, 2),
        ("b", 1, math.inf, 0, 2),
        ("weights", 1, -1, 0, 2),
        ("weights", 1, math.inf, 0, 2),
        ("limit", 0, -1, 0, 2),
        ("limit", 0, 1, 0, 0),
    ):
        original = a[key][index]
        a[key][index] = bad
        ti.linalg.device_csr_batch_matvec(**forward)
        ti.linalg.device_csr_batch_matvec(**adjoint)
        ti.linalg.device_csr_batch_least_squares(**a, mu=1)
        assert forward["status"].to_numpy().tolist() == adjoint["status"].to_numpy().tolist() == [product, 0]
        assert a["status"].to_numpy().tolist() == [solve, 0], (key, index, bad)
        for output, expected, failed in (
            (forward["out"], [9, 2, 0], product), (adjoint["out"], [3, 7, 6, 0], product),
            (a["x"], [1, 0, 2, 0], solve),
        ):
            first = [0] * len(expected) if failed else expected
            np.testing.assert_allclose(output.to_numpy(), first + expected, rtol=2e-6)
        np.testing.assert_allclose(a["gradient"].to_numpy(), [0] * 8, atol=1e-5)
        a[key][index] = original


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_one_dispatch_per_batch_operation():
    for slots in (1, 257):
        a, forward, adjoint = problem(slots)
        builder = ti.graph.GraphBuilder().device_csr_batch_matvec(**forward)
        builder.device_csr_batch_matvec(**adjoint)
        builder.device_csr_batch_least_squares(**a, mu=1)
        with closing(builder.compile()) as graph:
            nodes = graph._spec.nodes
            assert [node.executable.backend_command_plan.command_count for node in nodes] == [1, 1, 1]
            assert len({node.executable.graph_physical_plan_id for node in nodes}) == 3
            graph.submit(graph.bind({})).wait()
            np.testing.assert_array_equal(a["status"].to_numpy(), [0] * slots)
            np.testing.assert_allclose(a["x"].to_numpy(), [1, 0, 2, 0] * slots, rtol=2e-6)
            np.testing.assert_array_equal(forward["out"].to_numpy(), [9, 2, 0] * slots)
            np.testing.assert_array_equal(adjoint["out"].to_numpy(), [3, 7, 6, 0] * slots)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_storage_and_plan_identity():
    a = buffers(dtype=ti.f64)
    a["status"].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        op = owner.device_csr_batch_least_squares
        for change in (dict(weights=a["b"]), dict(direction=a["x"]), dict(shapes=a["states"]),
                       dict(upstream_status=a["status"])):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(a, **change), mu=1)
        for key in ("shapes", "states", "row_offsets", "column_indices", "b", "weights", "x", "direction", "limit"):
            with pytest.raises(ValueError):
                op(**dict(a, **{key: ti.ndarray(a[key].dtype, 3)}), mu=1)
        for key in ("shapes", "states", "gradient", "weights", "values", "direction"):
            with pytest.raises(TypeError):
                op(**dict(a, **{key: ti.ndarray(ti.f32, 8)}), mu=1)
        for key in ("mu", "atol"):
            for bad in (0, -1, math.nan, math.inf, True, 2**2000):
                with pytest.raises((TypeError, ValueError), match=key):
                    op(**a, **{"mu": 1, key: bad})
        for key, size in (("direction", 2**28), ("values", 2**28), ("row_offsets", 2**29)):
            shape = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    op(**a, mu=1)
            finally:
                a[key].shape = shape
        forward, _ = products(buffers(), 2)
        with pytest.raises(ValueError, match="orders"):
            owner.device_csr_batch_matvec(**forward, orders=ti.ndarray(ti.i32, 2))
        with pytest.raises(TypeError, match="transpose"):
            owner.device_csr_batch_matvec(**forward, transpose=1)

    ids = set()
    for args in (
        dict(a, mu=1, atol=1), dict(a, mu=1 + 2**-33, atol=1), dict(a, mu=1, atol=1 + 2**-33),
        dict(a, mu=1, atol=1, upstream_status=ti.ndarray(ti.i32, 2)),
        *(dict(buffers(**change), mu=1, atol=1) for change in (
            {}, dict(slots=1), dict(rows=2), dict(cols=3), dict(capacity=4),
        )),
    ):
        with closing(ti.graph.GraphBuilder().device_csr_batch_least_squares(**args).compile()) as graph:
            ids.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(ids) == 9
    assert a["status"].to_numpy().tolist() == [42, 42]
