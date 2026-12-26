"""Unsorted extrema, first input positions and device-controlled active ranges."""

from contextlib import closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from tests.python.graph.test_graph_reduction_recipe import _require_extrema_capabilities


def _check(output, indices, data, expected, empty):
    actual = output.to_numpy()
    wanted = np.array([data[i] if i >= 0 else empty for i in expected], dtype=data.dtype)
    np.testing.assert_array_equal(actual, wanted)
    if data.dtype.kind == "f":
        zeros = wanted == 0
        np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(wanted[zeros]))
    if indices is not None:
        np.testing.assert_array_equal(indices.to_numpy(), expected)


@pytest.mark.parametrize(
    "dtype, np_dtype",
    [
        (ti.i32, np.int32),
        (ti.u32, np.uint32),
        (ti.f32, np.float32),
        (ti.i64, np.int64),
        (ti.u64, np.uint64),
        (ti.f64, np.float64),
    ],
    ids=["i32", "u32", "f32", "i64", "u64", "f64"],
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_keyed_extrema(dtype, np_dtype):
    _require_extrema_capabilities(dtype)
    floating = np.issubdtype(np_dtype, np.floating)
    if floating:
        high, low, other = np.inf, -np.inf, np.nan
        small, large = 1.0, 1.0 + (2.0**-37 if dtype == ti.f64 else 2.0**-18)
    else:
        info = np.iinfo(np_dtype)
        high, low, other = info.max, info.min, info.max
        small, large = high - 2, high - 1
    raw = np.array([1, 0, 1, 2, 0, 3, 3, 4, 4, -1, 6, 4], np.int32)
    data = np.array([high, low, high, other, low, +0.0, -0.0, large, small, low, high, low], np_dtype)
    keys, values = ti.ndarray(ti.i32, len(raw)), ti.ndarray(dtype, len(raw))
    output, indices = ti.ndarray(dtype, 6), ti.ndarray(ti.i32, 6)
    extent = ti.DeviceExtent(len(raw))
    prefix = ti.algorithms.DevicePrefix(values, extent)
    values.from_numpy(data)
    keys.from_numpy(raw)
    reduce = ti.algorithms.experimental_grouped_reduce
    for op in ("min", "max"):
        empty = np.nan if floating else high if op == "min" else low
        expected = [1, 0, -1 if floating else 3, 6 if floating and op == "min" else 5, 8 if op == "min" else 7, -1]
        full = expected.copy()
        if op == "min":
            full[4] = 11
        for indexed in (True, False):
            origins = indices if indexed else None
            reduce(keys, values, output, op=op, indices=origins)
            _check(output, origins, data, full, empty)
            builder = ti.graph.GraphBuilder()
            builder.keyed_reduce(keys, values, output, op=op, indices=origins)
            limited = ti.ndarray(dtype, 6)
            locations = ti.ndarray(ti.i32, 6) if indexed else None
            builder.keyed_reduce(keys, values, limited, op=op, indices=locations, extent=extent)
            with closing(builder.compile()) as graph:
                for count, wanted in ((11, expected), (0, [-1] * 6), (12, full)):
                    extent.state.from_numpy(np.array([count, 1], np.int32))
                    assert prefix.grouped_reduce(keys, limited, op=op, indices=locations) is limited
                    _check(limited, locations, data, wanted, empty)
                    limited.fill(11)
                    graph.run({})
                    _check(output, origins, data, full, empty)
                    _check(limited, locations, data, wanted, empty)
                    np.testing.assert_array_equal(extent.state.to_numpy(), [count, 1])
    np.testing.assert_array_equal(keys.to_numpy(), raw)
    np.testing.assert_array_equal(values.to_numpy(), data)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_keyed_bindings_and_identity():
    keys, values, output, indices = (ti.ndarray(ti.i32, 2) for _ in range(4))
    extent = ti.DeviceExtent(2)
    for reduce in (ti.algorithms.experimental_grouped_reduce, ti.graph.GraphBuilder().keyed_reduce):
        with pytest.raises(ValueError, match="min or max"):
            reduce(keys, values, output, indices=indices)
        with pytest.raises(TypeError, match="i32"):
            reduce(keys, values, output, op="max", indices=ti.ndarray(ti.u32, 2))
        with pytest.raises(ValueError, match="group count"):
            reduce(keys, values, output, op="min", indices=ti.ndarray(ti.i32, 3))
        with pytest.raises(ValueError, match="capacity"):
            reduce(keys, values, output, op="min", extent=ti.DeviceExtent(3))
        with pytest.raises(TypeError, match="DeviceExtent"):
            reduce(keys, values, output, op="min", extent=extent.state)
        for alias in (keys, values, output, extent.state):
            with pytest.raises(ValueError, match="alias"):
                reduce(keys, values, output, op="min", extent=extent, indices=alias)
        with pytest.raises(ValueError, match="alias"):
            reduce(extent.state, values, output, op="min", extent=extent)
    with pytest.raises(ValueError, match="max_groups"):
        ti.algorithms.experimental_grouped_reduce(
            keys, values, output, op="min", workspace=ti.algorithms.GroupedReduceWorkspace(max_groups=1)
        )
    with pytest.raises(NotImplementedError, match="auto"):
        ti.algorithms.experimental_grouped_reduce(keys, values, output, op="max", method="cpu_native")
    recipes = set()
    for origins in (None, indices):
        for limit in (None, extent):
            builder = ti.graph.GraphBuilder()
            builder.keyed_reduce(keys, values, output, op="min", indices=origins, extent=limit)
            source = builder._graph_native_algorithm_sources[0]
            recipes.add(source.selected_recipe_id)
            assert ("indices" in source.semantics) == (origins is not None)
            assert ("extent" in source.semantics) == (limit is not None)
    assert len(recipes) == 4
    frozen = builder.freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
