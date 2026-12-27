"""Fixed-size topology contracts and raw CSR partition invariants."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_components import buffers
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_component_contracts():
    a, e = buffers()
    args = dict(
        row_offsets=a["rows"], column_indices=a["columns"], labels=a["labels"], component_ids=a["ids"],
        representatives=a["representatives"], status=a["status"], extent=e["edges"],
        component_extent=e["groups"], vertex_extent=e["vertices"],
    )
    a["status"].fill(42)
    for owner in (ti.algorithms, ti.graph.GraphBuilder()):
        run = owner.device_csr_components
        for bad in (
            dict(labels=a["loads"]), dict(component_ids=a["labels"]), dict(representatives=a["ids"]),
            dict(upstream_status=a["status"]), dict(status=a["ids"]), dict(column_indices=a["rows"]),
            dict(extent=None), dict(vertex_extent=e["groups"]), dict(component_extent=e["edges"]),
            dict(extent=ti.DeviceExtent(9)), dict(vertex_extent=ti.DeviceExtent(6)),
            dict(component_extent=ti.DeviceExtent(6)), dict(row_offsets=ti.ndarray(ti.i32, (2, 4))),
            dict(column_indices=ti.ndarray(ti.i64, 8)), dict(upstream_status=a["rows"]),
        ):
            with pytest.raises((TypeError, ValueError)):
                run(**{**args, **bad})
        for key in ("rows", "columns", "labels", "representatives"):
            old = a[key].shape
            try:
                a[key].shape = (2**29,)
                with pytest.raises(ValueError, match="byte range"):
                    run(**args)
            finally:
                a[key].shape = old

    plans = set()
    for extra in ({}, dict(upstream_status=a["assembled"])):
        builder = ti.graph.GraphBuilder().device_csr_components(**args, **extra)
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            plans.add(node.graph_physical_plan_id)
            reads = {"row_offsets", "column_indices", "edge_state", "upstream_status"}
            assert [e.access for e in node.resource_effects] == [
                GraphAccess.READ if k in reads else GraphAccess.WRITE for k in node._arrays
            ]
    assert len(plans) == 2 and a["status"][0] == 42


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_integer_components():
    # No scalar weights, prior status or floating-point operations required.
    n = 33
    extent, groups, vertices = (ti.DeviceExtent(k) for k in (2*n, n, n))
    rows, cols, labels, ids, leaders, status = (ti.ndarray(ti.i32, k) for k in (n+1, 2*n, n, n, n, 1))
    rng = np.random.default_rng(787)
    chain = [(i, i-1) for i in range(1, n)]
    forest = [(i, i-d) for d in (1, 2, 4, 8, 16) for i in range(2*d-1, n-1, 2*d)]
    for edges in (chain, [], forest, [(0, 0)], list(map(tuple, rng.integers(n, size=(2*n, 2))))):
        adjacency = np.eye(n, dtype=bool)
        offsets, indices = [0], []
        for i in range(n):
            for u, v in edges:
                if i == u:
                    adjacency[u, v] = adjacency[v, u] = True
                    indices.append(v)
            offsets.append(len(indices))
        for i in range(n):
            adjacency |= adjacency[:, i:i+1] & adjacency[i:i+1, :]
        expected = adjacency.argmax(axis=1)
        unique, inverse = np.unique(expected, return_inverse=True)
        rows.from_numpy(np.asarray(offsets, np.int32))
        cols.from_numpy(np.asarray(indices + [-1]*(2*n-len(edges)), np.int32))
        extent.set(len(edges))
        ti.algorithms.device_csr_components(
            rows, cols, labels, ids, leaders, status, extent=extent, component_extent=groups, vertex_extent=vertices,
        )
        assert status[0] == 0
        np.testing.assert_array_equal(vertices.state.to_numpy(), [n, 0])
        np.testing.assert_array_equal(groups.state.to_numpy(), [len(unique), 0])
        np.testing.assert_array_equal(labels.to_numpy(), expected)
        np.testing.assert_array_equal(ids.to_numpy(), inverse)
        np.testing.assert_array_equal(leaders.to_numpy(), [*unique, *([-1]*(n-len(unique)))])
