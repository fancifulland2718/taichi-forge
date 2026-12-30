"""Contracts for bounded sparse interpolation on sparse grids."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from tests import test_utils


def buffers(n=4, v=4, dim=2, c=4):
    return dict(
        cells=ti.ndarray(ti.i32, (n, dim + 1)), fractions=ti.ndarray(ti.f32, (n, dim)),
        nodes=ti.ndarray(ti.i32, (v, dim + 1)), offsets=ti.ndarray(ti.i32, n + 1),
        columns=ti.ndarray(ti.i32, c), weights=ti.ndarray(ti.f32, c),
        workspace=ti.ndarray(ti.i32, 3 * v), status=ti.ndarray(ti.i32, 1),
        point_extent=ti.DeviceExtent(n), node_extent=ti.DeviceExtent(v), extent=ti.DeviceExtent(c),
    )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_grid_interpolation_bindings():
    a = buffers()
    for change in (
        dict(nodes=a["cells"]), dict(basis="cubic"), dict(upstream_status=a["status"]),
        dict(point_extent=a["node_extent"]), dict(extent=a["point_extent"]), dict(node_extent=None),
        dict(fractions=ti.ndarray(ti.i32, (4, 2))), dict(fractions=ti.ndarray(ti.f32, (4, 4))),
        dict(cells=ti.ndarray(ti.i32, (4, 4))), dict(workspace=ti.ndarray(ti.i32, 11)),
        dict(offsets=ti.ndarray(ti.i32, 4)), dict(point_extent=ti.DeviceExtent(3)),
        dict(weights=a["columns"]),
    ):
        with pytest.raises((ValueError, TypeError)):
            ti.geometry.device_grid_interpolation(**dict(a, **change))
    for name in ("point_extent", "node_extent", "extent"):
        with pytest.raises(ValueError, match="byte range"):
            ti.geometry.device_grid_interpolation(**dict(a, **{name: ti.DeviceExtent(2**29)}))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_grid_interpolation_identity():
    plans = set()
    for a in (
        buffers(), buffers(n=3), buffers(v=2), buffers(dim=3), buffers(c=3),
        dict(buffers(), basis="quadratic"), dict(buffers(), upstream_status=ti.ndarray(ti.i32, 1)),
    ):
        b = ti.graph.GraphBuilder()
        b.device_grid_interpolation(**a)
        with closing(b.compile()) as graph:
            op = graph._spec.nodes[0].executable
            plans.add(op.graph_physical_plan_id)
            reads = ("cells", "fractions", "point_state", "upstream_status")
            for effect in op.resource_effects:
                key = effect.resource.removeprefix("fixed_device_grid_interpolation_")
                assert effect.access == (GraphAccess.READ if key in reads else GraphAccess.WRITE)
    assert len(plans) == 7


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_grid_interpolation_support():
    for dim, basis, factors in ((3, "linear", [0.75, 0.25]), (2, "quadratic", [0.03125, 0.6875, 0.28125])):
        expected = np.array([1.0])
        for _ in range(dim):
            expected = np.kron(expected, factors)
        size = len(expected)
        a = buffers(n=2, v=size, dim=dim, c=2 * size)
        a["fractions"].fill(0.25)
        a["cells"].fill(-1)
        b = ti.graph.GraphBuilder()
        b.device_grid_interpolation(**a, basis=basis)
        with closing(b.compile()) as graph:
            bound = graph.bind({})
            for state in ([2, 0], [-1, 0], [1, 1], [3, 0], [2, 0]):
                a["point_extent"].state.from_numpy(np.array(state, np.int32))
                graph.submit(bound).wait()
                if state != [2, 0]:
                    assert a["status"][0] == 4
                    assert a["node_extent"].state.to_numpy().tolist() == [0, 1]
                    assert a["extent"].state.to_numpy().tolist() == [0, 1]
                    assert not a["weights"].to_numpy().any()
                else:
                    assert a["status"][0] == 0
                    assert a["node_extent"].state.to_numpy().tolist() == [size, 0]
                    assert a["extent"].state.to_numpy().tolist() == [2 * size, 0]
                    assert a["columns"].to_numpy().tolist() == list(range(size)) * 2
                    np.testing.assert_array_equal(a["weights"].to_numpy(), np.tile(expected, 2))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_quadratic_gradient_reuses_full_value_rows_across_knots():
    # Adjacent stencils share columns. At x=0 the center derivative is
    # absent despite full value support. At x=0.5 the value row is sparse.
    a = buffers(n=4, v=12, dim=2, c=69)
    a["offsets"] = ti.ndarray(ti.i32, 13)
    a["gradient_spacing"] = ti.ndarray(ti.f32, 2)
    a["gradient_spacing"].fill(1)
    a["cells"].from_numpy(np.asarray([[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], np.int32))
    a["fractions"].from_numpy(np.asarray([[x, 0.25] for x in (0.25, 0, 0.5, 0.25)], np.float32))
    first = list(range(9))
    second = [1, 2, 9, 4, 5, 10, 7, 8, 11]
    sparse = [1, 2, 4, 5, 7, 8]
    expected = first * 3 + second + [1, 9, 4, 10, 7, 11] + second + sparse * 3
    for n in (3, 4, 3):
        a["point_extent"].state.from_numpy(np.array([n, 0], np.int32))
        ti.geometry.device_grid_interpolation(**a, basis="quadratic")
        if n == 4:
            assert a["status"][0] == 3
            assert not a["offsets"].to_numpy().any()
            assert (a["columns"].to_numpy() == -1).all()
            assert not a["weights"].to_numpy().any()
        else:
            assert a["status"][0] == 0
            assert a["offsets"].to_numpy().tolist() == [0, 9, 18, 27, 36, 42, 51, 57, 63, 69, 69, 69, 69]
            assert a["columns"].to_numpy().tolist() == expected
