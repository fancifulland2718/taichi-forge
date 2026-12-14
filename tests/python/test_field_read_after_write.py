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


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_coherence_scope(tmp_path):
    n = 513
    x, y = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, n).place(x, y)
    v = ti.Vector.field(2, ti.i32, n)

    @ti.kernel
    def disjoint():
        for i in range(n):
            y[i] = x[i] + x[(i + 1) % n]

    @ti.kernel
    def loop_carried():
        for i in range(n):
            for j in range(3):
                x[i] = x[i] + 1

    @ti.kernel
    def indirect():
        for i in range(n):
            v[i][i & 1] = i + 1
            y[i] = v[i][0]

    a = np.arange(n, dtype=np.int32)
    x.from_numpy(a)
    disjoint()
    np.testing.assert_array_equal(y.to_numpy(), a + np.roll(a, -1))
    loop_carried()
    np.testing.assert_array_equal(x.to_numpy(), a + 3)
    v.fill(-7)
    indirect()
    np.testing.assert_array_equal(y.to_numpy(), np.where(a & 1, -7, a + 1))

    module = ti.aot.Module(ti.vulkan)
    for kernel in (disjoint, loop_carried, indirect):
        module.add_kernel(kernel)
    module.save(str(tmp_path))

    # Inspect instructions, not byte substrings that can match embedded data.
    for name, required in (
        ("disjoint", False),
        ("loop_carried", True),
        ("indirect", True),
    ):
        (path,) = tmp_path.glob(f"{name}*.spv")
        words = np.fromfile(path, "<u4")
        i = 5
        coherent = False
        while i < len(words):
            size, opcode = divmod(int(words[i]), 65536)
            assert size > 0
            if opcode == 71 and words[i + 2] == 23:  # OpDecorate <id> Coherent
                coherent = True
            i += size
        assert coherent == required, name
