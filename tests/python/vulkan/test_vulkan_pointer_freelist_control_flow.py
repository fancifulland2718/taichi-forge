"""Vulkan sparse activation, recycling and boolean queries."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_pointer_parallel_pop_retains_each_winning_slot(monkeypatch):
    monkeypatch.setenv("TI_VULKAN_VALIDATE_SPIRV", "1")
    values = ti.field(ti.i32)
    # Multiple parents require allocated slots even with default settings.
    node = ti.root.dense(ti.i, 2).pointer(ti.j, 1)
    node.place(values)

    @ti.kernel
    def fill(offset: ti.i32):
        for i in range(2):
            values[i, 0] = offset + i

    @ti.kernel
    def clear():
        for i in range(2):
            ti.deactivate(node, [i, 0])

    @ti.kernel
    def touch():
        values[0, 0] = 1234

    fill(700)
    for offset in (800, 900):
        clear()
        fill(offset)
        np.testing.assert_array_equal(values.to_numpy().ravel(), [offset, offset + 1])
        touch()
        np.testing.assert_array_equal(values.to_numpy().ravel(), [1234, offset + 1])


@pytest.mark.parametrize("kind", ["pointer", "bitmasked", "hash"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_snode_is_active_boolean_and_integer_uses(kind, monkeypatch):
    monkeypatch.setenv("TI_VULKAN_VALIDATE_SPIRV", "1")
    value = ti.field(ti.i32)
    if kind == "hash":
        node = ti.root.hash(ti.i, 4, capacity=4)
    else:
        node = getattr(ti.root, kind)(ti.i, 4)
    node.place(value)
    result = ti.field(ti.i32, shape=(4, 2))

    @ti.kernel
    def query():
        for i in range(4):
            active = ti.is_active(node, i)
            result[i, 0] = active
            result[i, 1] = 7 if active else 3

    value[0] = 42
    query()
    np.testing.assert_array_equal(result.to_numpy(), [[1, 7], [0, 3], [0, 3], [0, 3]])
    node.deactivate_all()
    query()
    np.testing.assert_array_equal(result.to_numpy(), [[0, 3]] * 4)


@test_utils.test(
    arch=ti.vulkan,
    offline_cache=False,
    vulkan_pointer_independent_pool=True,
    vulkan_pointer_deterministic_slot=False,
)
def test_pointer_freelist_structured_bump_pop_and_payload_reset(monkeypatch):
    monkeypatch.setenv("TI_VULKAN_VALIDATE_SPIRV", "1")
    values = ti.field(ti.f32)
    pointer = ti.root.pointer(ti.i, 4)
    pointer.bitmasked(ti.i, 2).place(values)

    @ti.kernel
    def seed():
        values[2] = 1
        values[3] = 8
        values[5] = 2

    @ti.kernel
    def recycle():
        ti.deactivate(pointer, 1)
        values[0] = 4

    @ti.kernel
    def clear():
        for i in range(4):
            ti.deactivate(pointer, i)

    @ti.kernel
    def total() -> ti.f32:
        result = 0.0
        for i in values:
            result += values[i]
        return result

    for _ in range(2):
        seed()
        assert total() == 11
        recycle()
        assert total() == 6  # The other bitmasked child was cleared on reuse.
        clear()
        assert total() == 0
