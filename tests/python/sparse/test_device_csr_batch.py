"""Per-slot stopping, addressing and plan specialization for device CSR batches."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload
from tests import test_utils


def problem(slots=2, order=1, capacity=1, dtype=ti.f32):
    indices = dict(
        orders=slots, states=slots * 2, row_offsets=slots * (order + 1), column_indices=slots * capacity,
        limit=slots, status=slots, iterations=slots,
    )
    n = slots * order
    vectors = dict(values=slots * capacity, b=n, x=n, residual=n, workspace=4 * n)
    a = {k: ti.ndarray(ti.i32, size) for k, size in indices.items()}
    a.update({k: ti.ndarray(dtype, size) for k, size in vectors.items()})
    return a


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_independent_tolerances():
    # With a single combined norm the second system would be accepted at zero steps.
    a = problem()
    a["initial"] = ti.ndarray(ti.f32, 2)
    upload(a, dict(
        orders=[1, 1], states=[1, 0] * 2, row_offsets=[0, 1] * 2, column_indices=[0, 0],
        values=[1, 1], initial=[2**20, 0], b=[2**20, 1], limit=[0, 0],
    ))
    a.update(atol=0, rtol=1e-5)
    with closing(ti.graph.GraphBuilder().device_csr_batch_solve(**a).compile()) as graph:
        bound = graph.bind({})
        for budget in (0, 1):
            a["limit"][1] = budget
            for eager in (True, False):
                if eager:
                    ti.linalg.device_csr_batch_solve(**a)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                assert a["status"].to_numpy().tolist() == [0, 1 - budget]
                assert a["iterations"].to_numpy().tolist() == [0, budget]
                assert a["x"].to_numpy().tolist() == [2**20, budget]
                assert a["residual"].to_numpy().tolist() == [0, 1 - budget]
                assert a["initial"].to_numpy().tolist() == [2**20, 0]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_local_failures_and_product():
    a = problem(3, 2, 2)
    upload(a, dict(
        orders=[2, 1, 2], states=[2, 0, 1, 0, 2, 0], row_offsets=[0, 1, 2, 0, 1, -1, 0, 1, 2],
        column_indices=[0, 1, 0, -1, 0, 1], values=[1, 1, 1, math.inf, 1, 1], limit=[1] * 3,
        b=[1, 2, 3, math.inf, 4, 4],
    ))
    mv = {k: a[k] for k in ("row_offsets", "column_indices", "values", "orders", "states", "status")}
    mv.update(x=a["b"], out=a["x"])
    for key, index, bad, solve_status, product_status in (
        ("column_indices", 2, 1, 2, 2),  # within capacity, outside actual order
        ("column_indices", 2, 2**31 - 1, 2, 2),
        ("row_offsets", 4, -1, 2, 2),
        ("orders", 1, 2**31 - 1, 2, 2),
        ("orders", 1, -1, 2, 2),
        ("orders", 1, 0, 6, 6),
        ("states", 2, -1, 4, 4),
        ("states", 3, -1, 4, 4),
        ("limit", 1, -1, 2, 0),
        ("values", 2, math.inf, 2, 2),
        ("values", 2, -1, 3, 0),
        ("b", 2, 2**-100, 3, 0),
        ("b", 2, 3, 0, 0),
    ):
        original = a[key][index]
        a[key][index] = bad
        ti.linalg.device_csr_batch_solve(**a, atol=0)
        assert a["status"].to_numpy().tolist() == [0, solve_status, 0], key
        assert a["x"].to_numpy().tolist() == [1, 2, 0 if solve_status else 3, 0, 4, 4]
        ti.linalg.device_csr_batch_matvec(**mv)
        assert a["status"].to_numpy().tolist() == [0, product_status, 0], key
        value = 0 if product_status else a["values"][2] * a["b"][2]
        assert a["x"].to_numpy().tolist() == [1, 2, value, 0, 4, 4]
        a[key][index] = original


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_one_dispatch_per_operation():
    for slots in (1, 257):
        a = problem(slots)
        rhs = list(range(1, slots + 1))
        upload(a, dict(
            orders=[1] * slots, states=[1, 0] * slots, row_offsets=[0, 1] * slots, column_indices=[0] * slots,
            values=[1] * slots, limit=[1] * slots, b=rhs,
        ))
        out, verified = ti.ndarray(ti.f32, slots), ti.ndarray(ti.i32, slots)
        builder = ti.graph.GraphBuilder().device_csr_batch_solve(**a)
        builder.device_csr_batch_matvec(
            a["row_offsets"], a["column_indices"], a["values"], a["x"], out, verified,
            orders=a["orders"], states=a["states"], upstream_status=a["status"],
        )
        with closing(builder.compile()) as graph:
            assert [node.executable.backend_command_plan.command_count for node in graph._spec.nodes] == [1, 1]
            bound = graph.bind({})
            for budget in (1, 3):
                a["limit"].fill(budget)
                graph.submit(bound).wait()
                # Rounding can leave a nonzero residual even for A=I.
                # Check acceptance against the stored iterate, including at the cap.
                x = a["x"].to_numpy()
                residual = np.asarray(rhs, dtype=np.float32) - x
                limited = np.abs(residual) > np.float32(1e-5)
                np.testing.assert_array_equal(a["residual"].to_numpy(), residual)
                np.testing.assert_array_equal(a["status"].to_numpy(), limited.astype(np.int32))
                np.testing.assert_array_equal(verified.to_numpy(), np.where(limited, 5, 0))
                np.testing.assert_array_equal(out.to_numpy(), np.where(limited, 0, x))
                np.testing.assert_allclose(x, rhs, rtol=2e-7, atol=0)
                if budget == 3:
                    assert not limited.any()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_storage_and_plans():
    a = problem(2, 1, 4, ti.f64)
    a["status"].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        op = owner.device_csr_batch_solve
        for change in (dict(workspace=a["values"]), dict(initial=a["x"]), dict(upstream_status=a["orders"])):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(a, **change))
        for key in ("x", "workspace", "orders", "states", "initial", "upstream_status"):
            with pytest.raises(TypeError):
                op(**dict(a, **{key: ti.ndarray(ti.f32, 2)}))
        for key in ("row_offsets", "column_indices", "orders", "states", "limit", "workspace", "x", "values"):
            with pytest.raises(ValueError):
                op(**dict(a, **{key: ti.ndarray(a[key].dtype, 3)}))
        for key, size in (("workspace", 2**28), ("column_indices", 2**29), ("orders", 2**29)):
            shape = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    op(**a)
            finally:
                a[key].shape = shape
        for change in (dict(rtol=math.nan), dict(atol=1e-310), dict(method="bicgstab", preconditioner="jacobi")):
            with pytest.raises(ValueError):
                op(**a, **change)
    keys = set()
    for variant in (
        a, problem(2, 1, 4), problem(2, 1, 5, ti.f64), problem(2, 2, 4, ti.f64), problem(1, 1, 4, ti.f64),
        dict(a, rtol=0.5), dict(a, atol=1), dict(a, atol=1 + 2**-33),
        dict(a, initial=ti.ndarray(ti.f64, 2)), dict(a, upstream_status=ti.ndarray(ti.i32, 2)),
    ):
        with closing(ti.graph.GraphBuilder().device_csr_batch_solve(**variant).compile()) as graph:
            keys.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(keys) == 10
    assert a["status"].to_numpy().tolist() == [42, 42]
