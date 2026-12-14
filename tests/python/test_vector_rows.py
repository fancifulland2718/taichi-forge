"""Interleaved gather from independently sized vector fields."""
import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.lang.misc import is_arch_supported


@pytest.mark.parametrize("arch", [ti.cpu, ti.cuda, ti.vulkan])
def test_vector_rows(arch):
    if not is_arch_supported(arch):
        pytest.skip("backend unavailable")
    ti.init(arch=arch, enable_fallback=False)
    try:
        xyz = ti.Vector.field(3, ti.f32, shape=(2, 4))
        uv = ti.Vector.field(2, ti.f32, shape=(2, 4))
        data = np.arange(40, dtype=np.float32).reshape(2, 4, 5)
        xyz.from_numpy(data[:, :, :3].copy())
        uv.from_numpy(data[:, :, 3:].copy())

        @ti.kernel
        def pack(batch: ti.i32, rows: ti.types.ndarray(ti.i32, ndim=1), out: ti.types.ndarray(ti.f32, ndim=1)):
            ti.algorithms.pack_vector_rows(xyz, batch, rows, out, 1, 6)
            ti.algorithms.pack_vector_rows(uv, batch, rows, out, 4, 6)

        for batch, selection in ((1, [3, 0, 3]), (0, [2])):
            rows = np.asarray(selection, np.int32)
            out = np.full(6 * len(rows) + 1, -1, np.float32)
            pack(batch, rows, out)
            np.testing.assert_array_equal(out[::6], -1)
            np.testing.assert_array_equal(out[:-1].reshape(-1, 6)[:, 1:], data[batch, rows])
    finally:
        ti.reset()
