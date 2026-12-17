import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize(
    "dtype,host_type", [(ti.u32, np.uint32), (ti.u64, np.uint64), (ti.i32, np.int32), (ti.i64, np.int64)]
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_integer_smoothstep(dtype, host_type):
    if ti.cfg.arch == ti.vulkan and dtype in (ti.i64, ti.u64):
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
            pytest.skip("Vulkan device lacks shaderInt64")

    @ti.kernel
    def evaluate(src: ti.types.ndarray(dtype, 2), out: ti.types.ndarray(ti.f32, 2)):
        for i in range(src.shape[0]):
            a, b, x = src[i, 0], src[i, 1], src[i, 2]
            out[i, 0] = ti.math.smoothstep(a, b, x)
            channels = ti.math.smoothstep(a, b, ti.Vector([x, a, b]))
            for j in ti.static(range(3)):
                out[i, j + 1] = channels[j]

    rows = [(a, a + w, x) for a in (2, 5, 16) for w in (2, 4, 8) for x in range(26)]
    info = np.iinfo(host_type)
    low, high = int(info.min), int(info.max)
    # Adjacent integers near the type limit collapse if cast to float first.
    rows.extend((high - 4, high, x) for x in (low, *range(high - 5, high + 1)))
    rows.extend((low, low + 4, x) for x in (*range(low, low + 6), high))
    rows.extend((low, high, x) for x in (low, 0, high))

    out = np.empty((len(rows), 4), np.float32)
    evaluate(np.array(rows, dtype=host_type), out)
    # Form exact integer differences in Python before converting to float.
    expected = []
    for a, b, x in rows:
        t = min(1, max(0, (x - a) / (b - a)))
        y = t * t * (3 - 2 * t)
        expected.append((y, y, 0, 1))
    np.testing.assert_array_equal(out, np.array(expected, np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_integer_smoothstep_mixed_edges():
    @ti.kernel
    def evaluate(x: ti.u32) -> ti.types.vector(4, ti.f32):
        a = ti.u32(2)
        return ti.Vector([
            ti.math.smoothstep(2, 4, x),
            ti.math.smoothstep(a, 4.0, x),
            ti.math.smoothstep(2.0, 4.0, x),
            ti.math.smoothstep(2.0, 4.0, ti.f32(x)),
        ])

    for x, expected in ((1, 0.0), (3, 0.5), (5, 1.0)):
        np.testing.assert_array_equal(evaluate(x).to_numpy(), [expected] * 4)
