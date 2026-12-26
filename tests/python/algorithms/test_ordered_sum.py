"""Both ordered operations must retain the selected strategy across replay."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _arrays():
    values = ti.ndarray(ti.f64, 6)
    keys = ti.ndarray(ti.i32, 6)
    accumulated, grouped = ti.ndarray(ti.f64, 4), ti.ndarray(ti.f64, 4)
    values.from_numpy(np.array([1, 99, 2**-33, -3, 88, -1], np.float64))
    keys.from_numpy(np.array([2, -1, 2, 0, 4, 2], np.int32))
    accumulated.from_numpy(np.array([10, 11, 12, 13], np.float64))
    grouped.fill(42)
    return values, keys, accumulated, grouped


def _require_f64():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
            pytest.skip("Vulkan ordered f64 needs shaderInt64 and shaderFloat64")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_direct_and_sequence():
    _require_f64()
    eps = 2**-33
    for replay in (False, True):
        values, keys, accumulated, grouped = _arrays()
        if replay:
            sequence = ti.algorithms.primitive_sequence()
            sequence.scatter_add(values, keys, accumulated, method="ordered")
            sequence.grouped_reduce(keys, values, grouped, method="ordered")
            run = sequence.run
        else:
            def run():
                ti.algorithms.experimental_scatter_add(values, keys, accumulated, method="ordered")
                ti.algorithms.experimental_grouped_reduce(keys, values, grouped, method="ordered")

        for i in (1, 2):
            run()
            assert accumulated.to_numpy().tolist() == [10 - 3 * i, 11, 12 + i * eps, 13]
            assert grouped.to_numpy().tolist() == [-3, 0, eps, 0]
        keys.from_numpy(np.array([-1, 4, -(2**31), 2**31 - 1, -1, -1], np.int32))
        run()
        assert accumulated.to_numpy().tolist() == [4, 11, 12 + 2 * eps, 13]
        assert grouped.to_numpy().tolist() == [0] * 4
        # Input order matters here, even with f64 throughout.
        keys.fill(1)
        values.from_numpy(np.array([2**60, 1, -(2**60), 2, 3, 4], np.float64))
        run()
        assert grouped.to_numpy().tolist() == [0, 9, 0, 0]
        assert accumulated.to_numpy().tolist() == [4, 9, 12 + 2 * eps, 13]
        if replay:
            assert sequence.workspace_bytes_peak == 0 and sequence.direct_plan_count == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_shared_workspace_does_not_select_previous_native_plan():
    values, keys, accumulated, grouped = _arrays()
    other = ti.ndarray(ti.f64, 4)
    add_ws = ti.algorithms.experimental_scatter_add(values, keys, other, method="cpu_native")
    group_ws = ti.algorithms.experimental_grouped_reduce(keys, values, other, method="cpu_native")
    other.fill(23)
    sequence = ti.algorithms.primitive_sequence()
    sequence.scatter_add(values, keys, accumulated, method="ordered", workspace=add_ws)
    sequence.grouped_reduce(keys, values, grouped, method="ordered", workspace=group_ws)
    sequence.prewarm().run()
    assert sequence.direct_plan_count == 0
    assert other.to_numpy().tolist() == [23] * 4
    assert accumulated.to_numpy().tolist() == [4, 11, 12 + 2**-32, 13]
    assert grouped.to_numpy().tolist() == [-3, 0, 2**-33, 0]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_ordered_rejects_before_write():
    values, keys, accumulated, grouped = _arrays()
    initial = [a.to_numpy().tobytes() for a in (values, keys, accumulated, grouped)]
    add, group = ti.algorithms.experimental_scatter_add, ti.algorithms.experimental_grouped_reduce
    small = ti.algorithms.ScatterAddWorkspace(max_items=5)
    few = ti.algorithms.GroupedReduceWorkspace(max_groups=3)
    for src, index, dst in (
        (values, keys, values), (values, keys, ti.ndarray(ti.f32, 4)), (values, ti.ndarray(ti.u32, 6), grouped),
        (values, ti.ndarray(ti.i32, 5), grouped), (ti.ndarray(ti.f64, (6, 1)), keys, grouped),
        (ti.ndarray(ti.f32, 6), keys, ti.ndarray(ti.f32, 4)),
    ):
        with pytest.raises((TypeError, ValueError)):
            add(src, index, dst, method="ordered")
        with pytest.raises((TypeError, ValueError)):
            group(index, src, dst, method="ordered")
    with pytest.raises(ValueError, match="max_items"):
        add(values, keys, accumulated, method="ordered", workspace=small)
    with pytest.raises(ValueError, match="max_groups"):
        group(keys, values, grouped, method="ordered", workspace=few)
    with pytest.raises(TypeError, match="ScatterAddWorkspace"):
        add(values, keys, accumulated, method="ordered", workspace=few)
    with pytest.raises(NotImplementedError):
        group(keys, values, grouped, op="max", method="ordered")
    with pytest.raises(ValueError, match="extent"):
        group(keys, values, grouped, method="ordered", extent=ti.DeviceExtent(6))
    sequence = ti.algorithms.primitive_sequence().scatter_add(values, keys, accumulated, method="ordered")
    with pytest.raises(ValueError, match="alias"):
        sequence.grouped_reduce(keys, values, values, method="ordered")
    assert [a.to_numpy().tobytes() for a in (values, keys, accumulated, grouped)] == initial
