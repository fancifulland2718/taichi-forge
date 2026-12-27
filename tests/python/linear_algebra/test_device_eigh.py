"""Resource effects, plan identity and signed spectral intervals."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import device_eigh as example
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_dense_factor import check_matrix_sizes
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_eigh_contract():
    for width in (4, 8):
        limit = 2**31 // width
        check_matrix_sizes(width, (limit - 1, 1))
        with pytest.raises(ValueError, match="byte range"):
            check_matrix_sizes(width, (2, limit // 2, 1))
        with pytest.raises(ValueError, match="positive"):
            check_matrix_sizes(width, (2, 0))
    a = example.buffers()
    k, s, q, d, es, b, x, status = (a[key] for key in ("a", "values", "vectors", "dual", "eig_status", "rhs", "out", "status"))
    for ops in (ti.linalg, ti.graph.GraphBuilder()):
        factor, project = ops.device_eigh, ops.device_modal_project
        for value in (0, -1, 2**31, False, 1.5):
            with pytest.raises(ValueError, match="max_sweeps"):
                factor(k, s, q, d, es, max_sweeps=value)
        for opts in (dict(lower=np.nan), dict(upper=np.inf), dict(lower=True), dict(upper="0"),
                     dict(lower=1, upper=1 + 2**-30), dict(lower=2.0**-127), dict(upper=2**140)):
            with pytest.raises((TypeError, ValueError)):
                project(s, q, d, es, b, x, status, **opts)
        with pytest.raises(ValueError, match="together"):
            factor(k, s, q, d, es, metric_factor=a["factor"])
        with pytest.raises(ValueError, match="alias"):
            factor(k, s, q, d, es, metric_factor=a["factor"], metric_status=es)
        with pytest.raises(ValueError, match="alias"):
            factor(k, s, q, q, es)
        with pytest.raises(ValueError, match="values"):
            factor(k, ti.ndarray(ti.f32, 4), q, d, es)
        with pytest.raises(ValueError, match="square"):
            factor(ti.ndarray(ti.f32, (2, 2)), s, q, d, es)
        with pytest.raises(TypeError, match="dual"):
            factor(k, s, q, ti.ndarray(ti.f64, d.shape), es)
        with pytest.raises(TypeError, match="status"):
            project(s, q, d, es, b, x, ti.ndarray(ti.f32, 2))
        with pytest.raises(ValueError, match="status"):
            project(s, q, d, ti.ndarray(ti.i32, 1), b, x, status)
        with pytest.raises(ValueError, match="rhs"):
            project(s, q, d, es, b, ti.ndarray(ti.f32, (2, 2, 1)), status)
        for dest, code in ((q, status), (b, status), (d, status), (x, es)):
            with pytest.raises(ValueError, match="alias"):
                project(s, q, d, es, b, dest, code)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_eigh_plans():
    ids = set()
    for dtype in (ti.f32, ti.f64):
        for group in ("single", "batch"):
            a = example.buffers(dtype, group=group)
            modes = a["values"], a["vectors"], a["dual"], a["eig_status"]
            builder = ti.graph.GraphBuilder()
            for count in (1, 32):
                builder.device_eigh(a["a"], *modes, max_sweeps=count)
            if group == "batch":
                builder.device_eigh(a["a"], *modes, metric_factor=a["factor"], metric_status=a["factor_status"])
            for lo, hi in ((0, None), (None, 0), (None, None), (-1, 1)):
                builder.device_modal_project(*modes, a["rhs"], a["out"], a["status"], lower=lo, upper=hi)
            with closing(builder.compile()) as graph:
                layout = [(1, 4)] * 2 + [(3, 4)] * int(group == "batch") + [(5, 2)] * 4
                assert len(graph._spec.nodes) == len(layout)
                for node, (reads, writes) in zip(graph._spec.nodes, layout):
                    op = node.executable
                    ids.add(op.graph_physical_plan_id)
                    assert op.exclusive_graph_submission
                    effects = [e.access for e in op.resource_effects]
                    assert effects == [GraphAccess.READ] * reads + [GraphAccess.WRITE] * writes
    assert len(ids) == 26


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_eigh_signed_interval_and_scale():
    n = 5
    a, q, d = (ti.ndarray(ti.f32, (n, n)) for _ in range(3))
    s = ti.ndarray(ti.f32, n)
    es, status = (ti.ndarray(ti.i32, 1) for _ in range(2))
    b, x = (ti.ndarray(ti.f32, (n, 1)) for _ in range(2))
    b.fill(1)
    for scale in (2.0**-90, 1.0, 2.0**90):
        matrix = np.diag(np.array([2, 0, -1, -2, 1], dtype=np.float32) * scale)
        matrix[np.triu_indices(n, 1)] = np.nan  # Only the lower triangle is authoritative.
        a.from_numpy(matrix)
        ti.linalg.device_eigh(a, s, q, d, es)
        ti.linalg.device_modal_project(s, q, d, es, b, x, status, lower=-scale, upper=scale)
        ti.sync()
        assert es[0] == status[0] == 0
        np.testing.assert_array_equal(s.to_numpy(), np.arange(-2, 3) * scale)
        np.testing.assert_array_equal(x.to_numpy().ravel(), [0, 1, 1, 0, 0])
