"""Public algorithm names and workspaces shared with older applications."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def test_public_primitive_names_share_implementations_and_contracts():
    for name in (
        "compact", "run_length_encode", "unique", "unique_by_key", "segmented_reduce", "segmented_scan",
        "reduce", "histogram", "transform", "gather", "scatter", "scatter_add", "bucket_builder", "grouped_reduce",
    ):
        legacy = "experimental_" + name
        fn = getattr(ti.algorithms, name)
        assert fn is getattr(ti.algorithms, legacy)
        assert fn.__name__ == name
        contract = ti.algorithms.primitive_capability(name)
        assert contract is ti.algorithms.primitive_capability(legacy)
        assert contract.entry_points[0] == name
        assert legacy in contract.entry_points


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_public_primitive_error_uses_current_name():
    values = ti.ndarray(ti.i32, 2)
    out = ti.ndarray(ti.i32, 2)
    flags = ti.ndarray(ti.i32, 1)
    count = ti.ndarray(ti.i32, 1)
    for compact in (ti.algorithms.compact, ti.algorithms.experimental_compact):
        with pytest.raises(ValueError, match=r"^compact\(\) values and flags must have the same length"):
            compact(values, flags, out, count)
    with pytest.raises(ValueError, match=r"^gather\(\) expects indices and destination sizes to match"):
        ti.algorithms.gather(values, flags, out)


def _array(*values):
    buf = ti.ndarray(ti.i32, len(values))
    buf.from_numpy(np.asarray(values, dtype=np.int32))
    return buf


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_public_primitives_reuse_with_legacy_callers():
    # Switch spellings without resetting the program or clearing its workspaces.
    alg = ti.algorithms
    keys = _array(0, 0, 1, 1)
    indices = _array(2, 0, 3, 1)
    flags = _array(0, 1, 1, 0)
    layout = alg.SegmentedLayout.from_offsets(np.array([0, 2, 4], np.int32), capacity=4)
    values = ti.ndarray(ti.i32, 4)
    out = ti.ndarray(ti.i32, 4)
    packed = ti.ndarray(ti.i32, 4)
    count = ti.ndarray(ti.i32, 1)
    bins = ti.ndarray(ti.i32, 2)
    offsets = ti.ndarray(ti.i32, 3)

    def expect(buf, expected):
        np.testing.assert_array_equal(buf.to_numpy()[: len(expected)], expected)

    for prefix, k in (("", 1), ("experimental_", 3), ("", 2)):

        def call(name, *args, **kwargs):
            getattr(alg, prefix + name)(*args, **kwargs)

        values.from_numpy(np.array([1, 2, 3, 4], np.int32) * k)
        call("compact", values, flags, out, count)
        expect(count, [2])
        expect(out, [2 * k, 3 * k])
        call("run_length_encode", keys, out, packed, count)
        expect(count, [2])
        expect(out, [0, 1])
        expect(packed, [2, 2])
        out.fill(-1)
        count.fill(-1)
        call("unique", keys, out, count)
        expect(count, [2])
        expect(out, [0, 1])
        out.fill(-1)
        count.fill(-1)
        call("unique_by_key", keys, values, out, packed, count)
        expect(count, [2])
        expect(out, [0, 1])
        expect(packed, [k, 3 * k])
        call("segmented_reduce", values, layout, bins)
        expect(bins, [3 * k, 7 * k])
        call("segmented_scan", values, layout, out)
        expect(out, [k, 3 * k, 3 * k, 7 * k])
        call("reduce", values, count)
        expect(count, [10 * k])
        call("histogram", keys, bins)
        expect(bins, [2, 2])
        call("transform", values, out, scale=2, bias=-1)
        expect(out, [2 * k - 1, 4 * k - 1, 6 * k - 1, 8 * k - 1])
        call("gather", values, indices, out)
        expect(out, [3 * k, k, 4 * k, 2 * k])
        call("scatter", values, indices, out)
        expect(out, [2 * k, 4 * k, k, 3 * k])
        bins.fill(1)
        call("scatter_add", values, keys, bins)
        expect(bins, [1 + 3 * k, 1 + 7 * k])
        call("bucket_builder", keys, values, offsets, out)
        expect(offsets, [0, 2, 4])
        np.testing.assert_array_equal(np.sort(out.to_numpy().reshape(2, 2)), [[k, 2 * k], [3 * k, 4 * k]])
        call("grouped_reduce", keys, values, bins)
        expect(bins, [3 * k, 7 * k])
