"""Intra-invocation field dependencies, independent of scan and sort."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("dtype", [ti.i32, ti.f32])
@test_utils.test()
def test_field_read_after_write(dtype):
    n = 513
    x = ti.field(dtype, n, offset=-17)
    y = ti.field(dtype, n, offset=-17)

    @ti.kernel
    def copy(seed: ti.i32):
        for i in x:
            x[i] = i + seed
            y[i] = x[i]

    @ti.kernel
    def update(seed: ti.i32):
        for j in range(n):
            i = j - 17
            x[i] = j + seed
            x[i] = x[i] * 2
            y[i] = x[i] + 1

    # A stale read can produce either the sentinel or the previous dispatch.
    x.fill(-1000)
    for seed in (23, 42):
        copy(seed)
        expected = np.arange(n) - 17 + seed
        np.testing.assert_array_equal(x.to_numpy(), expected)
        np.testing.assert_array_equal(y.to_numpy(), expected)
        update(seed)
        expected = (np.arange(n) + seed) * 2
        np.testing.assert_array_equal(x.to_numpy(), expected)
        np.testing.assert_array_equal(y.to_numpy(), expected + 1)
