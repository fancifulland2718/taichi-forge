import numpy as np
import taichi_forge as ti
from taichi_forge.algorithms import _algorithms

from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_scan_executor_owner():
    assert ti.algorithms.PrefixSumExecutor is _algorithms.PrefixSumExecutor
    assert ti.algorithms.PrefixSumExecutor.__module__.endswith("._scan_executor")
    for count in (1, 65, 257):
        values = ti.ndarray(ti.i32, count)
        executor = ti.algorithms.PrefixSumExecutor(count)
        for x in (
            np.arange(count, dtype=np.int32) % 13,
            np.ones(count, dtype=np.int32),
        ):
            values.from_numpy(x)
            executor.run(values)
            np.testing.assert_array_equal(values.to_numpy(), np.cumsum(x))


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_inclusive_scan_with_independent_offset_reference():
    # Read the input before the scan. An in-kernel duplicate Field can itself
    # be wrong, independently of the inclusive scan (legacy_component_probe).
    for offset in (0, -1, 1, 256, -256, -23333, 23333):
        for n in (512, 1024, 4096):
            values = ti.field(ti.i32, n, offset=offset)

            @ti.kernel
            def populate():
                for i in values:
                    values[i] = ti.random() * n

            populate()
            original = values.to_numpy()
            assert np.any(original)
            ti.algorithms.PrefixSumExecutor(n).run(values)
            np.testing.assert_array_equal(
                values.to_numpy(), np.cumsum(original, dtype=np.int32)
            )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_sort_payload_permutation():
    # Build the payload independently. A key and value with the same contents
    # would not detect accidentally sorting two tables independently.
    rng = np.random.default_rng(174)
    for n in (1, 256, 100001):
        for dtype, kind in ((ti.i32, np.int32), (ti.f32, np.float32)):
            x = rng.permutation(n).astype(kind)
            ids = rng.permutation(n).astype(kind)
            keys = ti.field(dtype, n)
            values = ti.field(dtype, n)
            keys.from_numpy(x)
            values.from_numpy(ids)
            ti.algorithms.parallel_sort(keys, values)
            order = np.argsort(x)
            np.testing.assert_array_equal(keys.to_numpy(), x[order])
            np.testing.assert_array_equal(values.to_numpy(), ids[order])
