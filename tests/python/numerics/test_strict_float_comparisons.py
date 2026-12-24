import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype,host_type", [(ti.f32, np.float32), (ti.f64, np.float64)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unordered_inequality(dtype, host_type):
    @ti.kernel
    def compare(a: ti.types.ndarray(dtype, 1), b: ti.types.ndarray(dtype, 1), out: ti.types.ndarray(ti.i32, 2)):
        for i in a:
            x, y = a[i], b[i]
            out[i, 0] = x != y
            out[i, 1] = x == y
            out[i, 2] = not (x == y)
            out[i, 3] = x != x
            out[i, 4] = x == x
            out[i, 5] = x < y
            out[i, 6] = x <= y
            out[i, 7] = x > y
            out[i, 8] = x >= y
            out[i, 9] = ti.math.nan != ti.math.nan
            out[i, 10] = 0
            if x != x:
                out[i, 10] = 1

    values = np.array([np.nan, -np.inf, -1, -0.0, 0, 1, np.inf], dtype=host_type)
    a, b = np.repeat(values, len(values)), np.tile(values, len(values))
    out = np.empty((len(a), 11), np.int32)
    compare(a, b, out)
    expected = [a != b, a == b, ~(a == b), a != a, a == a, a < b, a <= b, a > b, a >= b,
                np.ones_like(a, dtype=bool), np.isnan(a)]
    np.testing.assert_array_equal(out, np.column_stack(expected))
