import gc
import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan)
def test_out_of_order_snapshots_and_source_lifetime():
    counts = ti.ndarray(ti.i32, (5,))
    vectors = ti.Vector.ndarray(3, ti.f32, shape=2)
    odd = ti.ndarray(ti.u8, (3,))
    np.testing.assert_array_equal(ti.interop.readback_batch([odd]).wait()[0], [0, 0, 0])

    @ti.kernel
    def publish(counts: ti.types.ndarray(), vectors: ti.types.ndarray(dtype=ti.types.vector(3, ti.f32)),
                odd: ti.types.ndarray(), value: ti.i32):
        for i in counts:
            counts[i] = i + value
        for i in vectors:
            vectors[i] = ti.Vector([i, value, -value])
        for i in odd:
            odd[i] = ti.cast(value + i, ti.u8)

    publish(counts, vectors, odd, 7)
    stats = ti.lang.impl.get_runtime().prog._graph_observation_staging_stats
    initial = stats()
    first = ti.interop.readback_batch([odd, counts, vectors, counts])
    publish(counts, vectors, odd, 31)
    second = ti.interop.readback_batch([odd, counts, vectors])
    publish(counts, vectors, odd, 89)
    assert isinstance(first.done(), bool)
    assert stats()["completion_attached_batches"] == initial["completion_attached_batches"]
    for ticket, value in ((second, 31), (first, 7)):
        results = ticket.wait()
        assert results is ticket.wait() and ticket.done()
        np.testing.assert_array_equal(results[0], np.arange(3, dtype=np.uint8) + value)
        np.testing.assert_array_equal(results[1], np.arange(5) + value)
        np.testing.assert_array_equal(results[2], [[0, value, -value], [1, value, -value]])
    np.testing.assert_array_equal(first.wait()[3], first.wait()[1])
    assert stats()["completion_attached_batches"] - initial["completion_attached_batches"] == 2
    ephemeral = ti.ndarray(ti.i32, 2)
    ephemeral.fill(13)
    last = ti.interop.readback_batch([ephemeral])
    del ephemeral
    gc.collect()
    np.testing.assert_array_equal(last.wait()[0], [13, 13])


@test_utils.test(arch=ti.vulkan)
def test_readback_reset_and_invalid_batches():
    with pytest.raises(ValueError):
        ti.interop.readback_batch([])
    array = ti.ndarray(ti.i32, 4)
    with pytest.raises(TypeError):
        ti.interop.readback_batch([array, object()])
    array.fill(42)
    observed = ti.interop.readback_batch([array])
    result = observed.wait()
    pending = ti.interop.readback_batch([array])
    del array
    ti.reset()
    with pytest.raises(RuntimeError, match="reset"):
        pending.wait()
    np.testing.assert_array_equal(observed.wait()[0], result[0])


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_vulkan_interop_backend_guards(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    providers = ti.interop.capabilities()["providers"]
    assert not providers["vulkan_readback"]["available"]
    assert not providers["torch_vulkan"]["candidate"]
    with pytest.raises(RuntimeError, match="Vulkan Program"):
        ti.interop.readback_batch([])
    with pytest.raises(RuntimeError, match="Vulkan Program"):
        ti.interop.TorchVulkanBuffer(ti.i32, 1)


@test_utils.test(arch=ti.vulkan)
def test_readback_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert ti.interop.capabilities()["providers"]["vulkan_readback"]["available"]
    array = ti.ndarray(ti.i32, 1)
    array.fill(42)
    np.testing.assert_array_equal(ti.interop.readback_batch([array]).wait()[0], [42])
