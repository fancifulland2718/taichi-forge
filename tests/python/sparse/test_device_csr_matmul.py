"""Numerical isolation, storage bounds and identities for CSR block products."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess
from taichi_forge.linalg._device_csr_matmul import _dense_layout
from tests import test_utils


def put(data, dtype=ti.i32):
    host = np.array(data, np.int32 if dtype == ti.i32 else np.float32)
    result = ti.ndarray(dtype, host.shape)
    result.from_numpy(host)
    return result


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_csr_matmul_failures():
    # The second column alone overflows. All columns must be invalidated.
    offsets, indices = put([0, 2, 2]), put([0, 0])
    values = put([1, 1], ti.f32)
    maximum = np.finfo(np.float32).max
    x = put([[1, maximum], [2, 1]], ti.f32)
    out, status = ti.ndarray(ti.f32, (2, 2)), ti.ndarray(ti.i32, 1)
    extent = ti.DeviceExtent(2)
    extent.set(2)
    for transpose in (False, True):
        for first in (1, 2):
            out.fill(42)
            values[0] = first
            ti.linalg.device_csr_matmul(offsets, indices, values, x, out, status, extent=extent, transpose=transpose)
            assert status[0] == 4
            np.testing.assert_array_equal(out.to_numpy(), 0)

    # Slots own local offsets. The second slot's inactive input, coefficient,
    # column index and offset tails are all invalid if accidentally traversed.
    args = dict(
        row_offsets=put([0, 2, 2, 0, 1, -1]), column_indices=put([0, 0, 0, -1]),
        values=put([1, 1, 3, np.nan], ti.f32), orders=put([2, 1]), states=put([2, 0, 1, 0]),
        x=put([[[1, 2], [3, 4]], [[2, -1], [np.inf, 0]]], ti.f32),
        out=ti.ndarray(ti.f32, (2, 2, 2)), status=ti.ndarray(ti.i32, 2),
    )
    for transpose in (False, True):
        with closing(ti.graph.GraphBuilder().device_csr_batch_matmul(**args, transpose=transpose).compile()) as graph:
            bound = graph.bind({})
            for key, index, value, code in (
                ("orders", 0, 0, 6), ("orders", 0, 3, 2), ("states", 0, -1, 4), ("states", 1, 1, 4),
                ("row_offsets", 1, 3, 2), ("column_indices", 0, 2**31 - 1, 2),
                ("x", (0, 1, 1), np.nan, 2), ("values", 0, np.inf, 2), ("values", 1, None, 3),
                ("values", 1, 2.0**-130, 3),
                ("x", (0, 0, 1), maximum, 3), ("values", 0, 1, 0),
            ):
                old = args[key][index]
                if value is None:
                    # Keep the raw upload as an independent control for scalar assignment.
                    host = args[key].to_numpy()
                    host.view(np.uint32)[index] = 1 << 19  # f32 2**-130
                    args[key].from_numpy(host)
                    assert args[key].to_numpy().view(np.uint32)[index] == 1 << 19
                else:
                    args[key][index] = value
                args["out"].fill(42)
                graph.submit(bound).wait()
                np.testing.assert_array_equal(args["status"].to_numpy(), [code, 0], err_msg=f"{key} at {index}")
                np.testing.assert_array_equal(args["out"].to_numpy()[1], [[6, -3], [0, 0]])
                np.testing.assert_array_equal(args["out"].to_numpy()[0], 0 if code else [[2, 4], [0, 0]])
                args[key][index] = old


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_csr_matmul_contract():
    for dtype, limit in ((ti.f32, 2**29), (ti.f64, 2**28)):
        assert _dense_layout((limit - 1, 1), (1, 1), dtype, False, False) == (1, limit - 1, 1, 1)
        for x, out in (((limit, 1), (1, 1)), ((1, 2), (limit // 2, 2)), ((2, 1, 1), (2, limit // 2, 1))):
            with pytest.raises(ValueError, match="byte range"):
                _dense_layout(x, out, dtype, len(x) == 3, False)
    for x, out in (((1, 2), (1, 1)), ((0, 1), (2, 1)), ((2,), (2,)), ((1, 2, 1), (2, 2, 1))):
        with pytest.raises(ValueError):
            _dense_layout(x, out, ti.f32, len(x) == 3, False)

    base = dict(
        row_offsets=put([0, 1, 2]), column_indices=put([1, 0]), values=put([2, 4], ti.f32),
        x=put([[1], [2]], ti.f32), out=put([[42], [42]], ti.f32), status=put([42]),
    )
    extent = ti.DeviceExtent(2)
    extent.set(2)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        for override in (
            dict(x=base["out"]), dict(column_indices=extent.state), dict(upstream_status=base["status"]),
            dict(row_offsets=put([0, 2])), dict(extent=ti.DeviceExtent(1)), dict(x=ti.ndarray(ti.f32, (2, 2))),
        ):
            with pytest.raises(ValueError):
                owner.device_csr_matmul(**dict(dict(base, extent=extent), **override))
        for override in (dict(x=ti.ndarray(ti.f64, (2, 1))), dict(status=put([0], ti.f32)), dict(transpose=1)):
            with pytest.raises(TypeError):
                owner.device_csr_matmul(**dict(base, **override), extent=extent)
        batch = dict(base, x=ti.ndarray(ti.f32, (1, 2, 1)), out=ti.ndarray(ti.f32, (1, 2, 1)), states=put([2, 0]))
        for override in (
            {}, dict(orders=put([2]), shapes=put([2, 2])), dict(shapes=put([2])),
            dict(orders=put([2]), out=ti.ndarray(ti.f32, (1, 3, 1))), dict(orders=put([2]), states=put([2])),
        ):
            with pytest.raises(ValueError):
                owner.device_csr_batch_matmul(**dict(batch, **override))
    assert base["status"][0] == 42
    np.testing.assert_array_equal(base["out"].to_numpy(), 42)
    ti.linalg.device_csr_matmul(**base, extent=extent)
    np.testing.assert_array_equal(base["out"].to_numpy(), [[4], [4]])
    ti.linalg.device_csr_matmul(**base, extent=extent, transpose=True)
    np.testing.assert_array_equal(base["out"].to_numpy(), [[8], [2]])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_csr_matmul_identity():
    ids = set()
    for dtype, width, transpose, chained, kind in (
        (ti.f32, 1, False, False, "single"), (ti.f32, 2, False, False, "single"),
        (ti.f32, 1, True, False, "single"), (ti.f32, 1, False, True, "single"),
        (ti.f64, 1, False, False, "single"), (ti.f32, 1, False, False, "orders"),
        (ti.f32, 1, False, False, "shapes"),
    ):
        builder = ti.graph.GraphBuilder()
        args = dict(
            row_offsets=put([0, 1, 2]), column_indices=put([1, 0]), values=ti.ndarray(dtype, 2),
            status=put([42]), upstream_status=put([0]) if chained else None,
        )
        shape = (2, width) if kind == "single" else (1, 2, width)
        args.update(x=ti.ndarray(dtype, shape), out=ti.ndarray(dtype, shape))
        if kind == "single":
            builder.device_csr_matmul(**args, extent=ti.DeviceExtent(2), transpose=transpose)
        else:
            args[kind] = put([2] if kind == "orders" else [2, 2])
            builder.device_csr_batch_matmul(**args, states=put([2, 0]))
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            ids.add(node.graph_physical_plan_id)
            for effect in node.resource_effects:
                key = effect.resource.removeprefix("fixed_device_csr_matmul_")
                assert effect.access == (GraphAccess.WRITE if key in ("status", "out") else GraphAccess.READ)
    assert len(ids) == 7
