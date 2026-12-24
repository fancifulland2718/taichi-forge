import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.algorithms._planning import _providers
from tests import test_utils


@test_utils.test(arch=ti.vulkan, fast_math=False)
def test_auto_aggregation_without_buffer_float64_add(monkeypatch):
    from taichi_forge.algorithms import _algorithms as alg

    values = ti.ndarray(ti.f64, 4)
    indices = ti.ndarray(ti.i32, 4)
    output = ti.ndarray(ti.f64, 3)
    values.from_numpy(np.array([1, 2, 3, 4], np.float64))
    indices.from_numpy(np.array([0, 1, 0, 0], np.int32))
    original = alg._prog_value_available

    def available(prog, name, *args):
        if name in ("vulkan_grouped_reduce_atomic_value_type_available", "vulkan_scatter_add_value_type_available"):
            return False
        return original(prog, name, *args)

    monkeypatch.setattr(_providers, "_prog_value_available", available)
    alg.experimental_grouped_reduce(indices, values, output)
    np.testing.assert_array_equal(output.to_numpy(), [8, 2, 0])
    output.fill(3)
    alg.experimental_scatter_add(values, indices, output)
    np.testing.assert_array_equal(output.to_numpy(), [11, 5, 3])


@pytest.mark.parametrize("matrix", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_counted_sort_graph_keeps_record_shape(matrix):
    keys = ti.ndarray(ti.i32, 17)
    count = ti.ndarray(ti.i32, 1)
    payload = ti.Matrix.ndarray(2, 2, ti.f32, 17) if matrix else ti.Vector.ndarray(3, ti.i32, 17)
    initial = np.arange(17, dtype=np.int32)[::-1].copy() % 5
    records = (np.arange(68, dtype=np.float32).reshape(17, 2, 2) if matrix
               else np.arange(51, dtype=np.int32).reshape(17, 3))
    plan = ti.algorithms.prepare_sort(keys, payload, count=count)
    assert plan.report()["workspace_bytes"] >= records.nbytes + initial.nbytes * 3
    builder = ti.graph.GraphBuilder()
    builder.append_native(plan.record())
    graph = builder.compile()
    plan.close()
    for n in (0, 1, 11, 17):
        keys.from_numpy(initial)
        payload.from_numpy(records)
        count.from_numpy(np.array([n], np.int32))
        graph.run({})
        order = np.arange(17)
        order[:n] = np.argsort(initial[:n], kind="stable")
        np.testing.assert_array_equal(keys.to_numpy(), initial[order])
        np.testing.assert_array_equal(payload.to_numpy(), records[order])


@pytest.mark.parametrize("dtype", ["i64", "u32", "u64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_prefix_integer_neutral_does_not_use_default_ip(dtype):
    @ti.kernel
    def publish(state: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.device_extent_publish(state, 4, 3)

    values = ti.ndarray(getattr(ti, dtype), 4)
    minimum = ti.ndarray(getattr(ti, dtype), 1)
    values.from_numpy(np.array([7, 2, 5, 0], dtype="int64" if dtype == "i64" else "uint" + dtype[1:]))
    extent = ti.DeviceExtent(4)
    publish(extent.state)
    prefix = ti.algorithms.device_prefix(values, extent)
    prefix.reduce(minimum, op="min")
    assert minimum.to_numpy()[0] == 2
    prefix.sort()
    np.testing.assert_array_equal(values.to_numpy()[:3], [2, 5, 7])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_multikey_float_payload_is_a_bitwise_permutation():
    keys = [ti.ndarray(ti.i32, 4) for _ in range(2)]
    keys[0].from_numpy(np.array([1, 0, 1, 0], np.int32))
    keys[1].fill(0)
    data = ti.ndarray(ti.f32, 4)
    raw = np.array([-0.0, 0.0, 1.0, -0.0], np.float32)
    data.from_numpy(raw)
    ti.algorithms.sort_by_key(keys, data)
    np.testing.assert_array_equal(data.to_numpy().view(np.uint32), raw[[1, 3, 0, 2]].view(np.uint32))
