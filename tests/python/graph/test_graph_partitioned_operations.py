"""Fixed-array Graph reductions and scans feeding ordinary dispatches."""

from itertools import pairwise

import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils


_DTYPES = pytest.mark.parametrize(
    "dtype, np_dtype",
    [
        (ti.i32, np.int32), (ti.u32, np.uint32), (ti.f32, np.float32),
        (ti.i64, np.int64), (ti.u64, np.uint64), (ti.f64, np.float64),
    ],
    ids=["i32", "u32", "f32", "i64", "u64", "f64"],
)


def _require_capabilities(dtype, *, extrema=False):
    if ti.cfg.arch != ti.vulkan:
        return
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if dtype == ti.f64 and not caps.get("spirv_has_float64"):
        pytest.skip("Vulkan f64 requires shaderFloat64")
    if (dtype in (ti.i64, ti.u64) or (extrema and dtype == ti.f64)) and not caps.get("spirv_has_int64"):
        pytest.skip("Vulkan 64-bit integer operations require shaderInt64")


def _bind_consumers(builder, dtype, outputs):
    @ti.kernel
    def consume(source: ti.types.ndarray(dtype, ndim=1), target: ti.types.ndarray(dtype, ndim=1)):
        for i in target:
            target[i] = source[i]

    # Bind each consumer to the exact array written by the preceding fixed action.
    bindings = dict(outputs)
    observed = {}
    for name, array in outputs.items():
        result = "observed_" + name
        observed[name] = ti.ndarray(dtype, array.shape)
        bindings[result] = observed[name]
        builder.dispatch(
            consume,
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1),
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, result, dtype, ndim=1),
        )
    graph = builder.compile()
    return graph, graph.bind(bindings), observed


@_DTYPES
@test_utils.test(arch=[ti.x64, ti.cuda, ti.vulkan], offline_cache=False)
def test_partitioned_sums_replay_into_dispatch(dtype, np_dtype):
    _require_capabilities(dtype)
    capacity, groups = 10, 5
    offsets = np.array([0, 0, 4, 4, 5, 8, 8], dtype=np.int32)
    layout = ti.algorithms.SegmentedLayout.from_offsets(offsets, capacity=capacity)
    values = ti.ndarray(dtype, capacity)
    keys = ti.ndarray(ti.i32, capacity)
    outputs = dict(
        reduced=ti.ndarray(dtype, layout.num_segments),
        inclusive=ti.ndarray(dtype, capacity),
        exclusive=ti.ndarray(dtype, capacity),
        keyed=ti.ndarray(dtype, groups),
    )
    for array in outputs.values():
        array.fill(73)
    builder = ti.graph.GraphBuilder()
    builder.segmented_reduce(values, layout, outputs["reduced"])
    builder.segmented_scan(values, layout, outputs["inclusive"], inclusive=True)
    builder.segmented_scan(values, layout, outputs["exclusive"], inclusive=False)
    builder.keyed_reduce(keys, values, outputs["keyed"])
    graph, bound, observed = _bind_consumers(builder, dtype, outputs)

    if np.issubdtype(np_dtype, np.floating):
        # A left fold loses the unit before cancellation in both segment 1 and group 2.
        large = 2 ** (np.finfo(np_dtype).nmant + 1)
        first = (large, 1, 0, -large)
    else:
        first = (np.iinfo(np_dtype).max, 1, 0, 2)
    for items, labels in (
        ((*first, 7, 5, 2, 3, 91, 92), (2, 2, 0, 2, 4, -1, 3, 0, 5, 8)),
        ((3, 9, 1, 8, 2, 6, 4, 7, 93, 94), (1, 3, 1, -1, 0, 3, 1, 2, 5, 7)),
    ):
        host = np.asarray(items, dtype=np_dtype)
        if dtype == ti.f64:
            host[4] += 2.0**-32  # Lost if the singleton segment narrows to f32.
        ids = np.asarray(labels, dtype=np.int32)
        values.from_numpy(host)
        keys.from_numpy(ids)
        graph.run(bound)
        reduced = np.zeros(layout.num_segments, dtype=np_dtype)
        inclusive = np.full_like(host, 73)
        exclusive = np.full_like(host, 73)
        for i, (begin, end) in enumerate(pairwise(offsets)):
            if begin < end:
                sums = host[begin:end].cumsum(dtype=np_dtype)
                reduced[i] = sums[-1]
                inclusive[begin:end] = sums
                exclusive[begin] = 0
                exclusive[begin + 1:end] = sums[:-1]
        keyed = np.zeros(groups, dtype=np_dtype)
        valid = (ids >= 0) & (ids < groups)
        np.add.at(keyed, ids[valid], host[valid])
        references = dict(reduced=reduced, inclusive=inclusive, exclusive=exclusive, keyed=keyed)
        for name, expected in references.items():
            np.testing.assert_array_equal(observed[name].to_numpy(), expected, err_msg=name)
        np.testing.assert_array_equal(values.to_numpy(), host)
        np.testing.assert_array_equal(keys.to_numpy(), ids)
    graph.close()


@_DTYPES
@test_utils.test(arch=[ti.x64, ti.cuda, ti.vulkan], offline_cache=False)
def test_partitioned_extrema_reset_empty_groups(dtype, np_dtype):
    _require_capabilities(dtype, extrema=True)
    floating = np.issubdtype(np_dtype, np.floating)
    if floating:
        rows = ((), (np.nan, np.nan), (np.nan, -3.5, 2.25), (0.0, -0.0), (-0.0, 0.0), (-np.inf, np.inf))
        minimum = (np.nan, np.nan, -3.5, -0.0, -0.0, -np.inf)
        maximum = (np.nan, np.nan, 2.25, 0.0, 0.0, np.inf)
    else:
        limits = np.iinfo(np_dtype)
        rows = ((), (limits.min, limits.min + 1), (limits.max - 3, limits.max), (8, 2), (3, limits.max - 1))
        minimum = [min(row, default=limits.max) for row in rows]
        maximum = [max(row, default=limits.min) for row in rows]
    lengths = [len(row) for row in rows]
    offsets = np.cumsum([0, *lengths], dtype=np.int32)
    host = np.array([x for row in rows for x in row] + [91, 92], dtype=np_dtype)
    layout = ti.algorithms.SegmentedLayout.from_offsets(offsets, capacity=len(host))
    keys = ti.ndarray(ti.i32, len(host))
    values = ti.ndarray(dtype, len(host))
    values.from_numpy(host)
    builder = ti.graph.GraphBuilder()
    outputs = {}
    for op in ("min", "max"):
        outputs[op] = ti.ndarray(dtype, len(rows))
        outputs["keyed_" + op] = ti.ndarray(dtype, len(rows))
        builder.segmented_reduce(values, layout, outputs[op], op=op)
        builder.keyed_reduce(keys, values, outputs["keyed_" + op], op=op)
        for inclusive in (True, False):
            scan = ti.ndarray(dtype, len(host))
            scan.fill(73)
            outputs[op + ("_inclusive" if inclusive else "_exclusive")] = scan
            builder.segmented_scan(values, layout, scan, inclusive=inclusive, op=op)
    graph, bound, observed = _bind_consumers(builder, dtype, outputs)
    for shift in (1, 2):
        # Move the empty row to a previously populated group without clearing outputs.
        groups = np.roll(np.arange(len(rows), dtype=np.int32), shift)
        keys.from_numpy(np.array([*np.repeat(groups, lengths), -1, len(rows)], dtype=np.int32))
        graph.run(bound)
        for op, reference in (("min", minimum), ("max", maximum)):
            expected = np.asarray(reference, dtype=np_dtype)
            inclusive = observed[op + "_inclusive"].to_numpy()
            exclusive = observed[op + "_exclusive"].to_numpy()
            for i, (begin, end) in enumerate(pairwise(offsets)):
                if end > begin:
                    np.testing.assert_equal(inclusive[end - 1], expected[i])
                    np.testing.assert_equal(exclusive[begin], expected[0])  # Empty prefix.
                    np.testing.assert_array_equal(exclusive[begin + 1:end], inclusive[begin:end - 1])
                    if floating and expected[i] == 0:
                        assert np.signbit(inclusive[end - 1]) == np.signbit(expected[i])
            for scan in (inclusive, exclusive):
                np.testing.assert_array_equal(scan[offsets[-1]:], [73, 73])
            for name, indices in ((op, slice(None)), ("keyed_" + op, groups)):
                actual = observed[name].to_numpy()[indices]
                np.testing.assert_array_equal(actual, expected, err_msg=name)
                if floating:
                    zero = expected == 0
                    np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))
    graph.close()


@test_utils.test(arch=[ti.x64, ti.cuda, ti.vulkan], offline_cache=False)
def test_partitioned_operations_reject_invalid_requests():
    layout = ti.algorithms.SegmentedLayout.from_offsets(np.arange(4, dtype=np.int32), capacity=3)
    keys, values, output = (ti.ndarray(ti.i32, 3) for _ in range(3))
    with pytest.raises(ValueError, match="sum"):
        ti.graph.GraphBuilder().segmented_scan(values, layout, output, op="product")
    with pytest.raises(ValueError, match="alias"):
        ti.graph.GraphBuilder().segmented_reduce(values, layout, values)
    with pytest.raises(TypeError, match="inclusive"):
        ti.graph.GraphBuilder().segmented_scan(values, layout, output, inclusive=1)
    with pytest.raises(ti.TaichiRuntimeError, match="disjoint"):
        ti.graph.GraphBuilder().segmented_scan(values, layout, values)
    with pytest.raises(ValueError, match="sum"):
        ti.graph.GraphBuilder().keyed_reduce(keys, values, output, op="product")
    for alias in (keys, values):
        with pytest.raises(ValueError, match="alias|disjoint"):
            ti.graph.GraphBuilder().keyed_reduce(keys, values, alias)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_partitioned_empty_active_range_preserves_scan_capacity():
    layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 0, 0], np.int32), capacity=3)
    values, prefix = (ti.ndarray(ti.i32, 3) for _ in range(2))
    totals = ti.ndarray(ti.i32, 2)
    prefix.fill(76)
    totals.fill(74)
    graph = ti.graph.GraphBuilder().segmented_reduce(values, layout, totals).segmented_scan(
        values, layout, prefix, inclusive=False
    ).compile()
    graph.run({})
    np.testing.assert_array_equal(totals.to_numpy(), [0, 0])
    np.testing.assert_array_equal(prefix.to_numpy(), [76, 76, 76])
    graph.close()


@pytest.mark.parametrize("operation", ["segmented_reduce", "segmented_scan", "keyed_reduce"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_partitioned_actions_reject_retired_arrays(operation):
    values, output = ti.ndarray(ti.f32, 4), ti.ndarray(ti.f32, 4)
    builder = ti.graph.GraphBuilder()
    if operation == "keyed_reduce":
        builder.keyed_reduce(ti.ndarray(ti.i32, 4), values, output)
    else:
        layout = ti.algorithms.SegmentedLayout.from_offsets(np.arange(5, dtype=np.int32), capacity=4)
        getattr(builder, operation)(values, layout, output)
    frozen = builder.freeze()
    first = frozen.compile()
    second = frozen.compile()
    assert first._spec.nodes[0].executable is not second._spec.nodes[0].executable
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        first.run({})
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
