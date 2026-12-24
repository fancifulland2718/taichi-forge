"""Numerical and SPIR-V checks for dense tensor accesses in fast Vulkan kernels."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _storage_loads(tmp_path, kernel):
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(kernel)
    module.save(str(tmp_path))
    (path,) = tmp_path.glob("*.spv")
    words = np.fromfile(path, "<u4")
    bindings, pointers = set(), {}
    count = 0
    i = 5
    while i < len(words):
        size, op = divmod(int(words[i]), 65536)
        assert size and i + size <= len(words)
        args = words[i + 1 : i + size]
        if op == 71 and args[1] == 33:  # OpDecorate Binding
            bindings.add(args[0])
        elif op in (65, 66):  # OpAccessChain or OpInBoundsAccessChain
            pointers[args[1]] = args[2]
        elif op == 61 and pointers.get(args[2]) in bindings:  # OpLoad
            count += 1
        i += size
    return count


@pytest.mark.parametrize("fast_math", [False, True])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_tensor_zero_products(tmp_path, fast_math):
    ti.cfg.fast_math = fast_math
    n = 257
    v = ti.Vector.field(3, ti.f32, n)
    m = ti.Matrix.field(2, 2, ti.f32, n)
    out = ti.Vector.field(3, ti.f32, n)
    mat = ti.Matrix.field(2, 2, ti.f32, n)

    @ti.kernel
    def clear():
        for i in range(n):
            out[i] = ti.zero(v[i])
            mat[i] = 0.0 * m[i]

    @ti.kernel
    def keep(scale: ti.f32):
        for i in range(n):
            out[i] = v[i] * ti.Vector([0.0, scale, 0.0])
            mat[i] = m[i] * ti.Matrix([[1.0, 0.0], [0.0, 2.0]])

    v.fill(-7)
    m.fill(3)
    keep(2.0)
    np.testing.assert_array_equal(out.to_numpy(), np.tile([0, -14, 0], (n, 1)))
    np.testing.assert_array_equal(mat.to_numpy(), np.tile([[3, 0], [0, 6]], (n, 1, 1)))
    clear()
    np.testing.assert_array_equal(out.to_numpy(), 0)
    np.testing.assert_array_equal(mat.to_numpy(), 0)
    assert _storage_loads(tmp_path, clear) == (0 if fast_math else 7)


@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_zero_product_keeps_effectful_index():
    visits = ti.field(ti.i32, shape=())
    src = ti.Vector.field(3, ti.f32, 64)
    out = ti.Vector.field(3, ti.f32, 64)

    @ti.kernel
    def clear():
        for i in range(64):
            out[i] = ti.zero(src[ti.atomic_add(visits[None], 1)])

    src.fill(17)
    out.fill(-1)
    clear()
    np.testing.assert_array_equal(out.to_numpy(), 0)
    assert visits[None] == 64


@pytest.mark.parametrize("dtype", [ti.f32, ti.i32, ti.u32])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_tensor_reuse(tmp_path, dtype):
    n = 257
    v = ti.Vector.field(3, dtype, n)
    out = ti.Vector.field(3, dtype, n)

    @ti.kernel
    def update():
        for i in range(n):
            v[i] = v[i] + ti.cast(1, dtype)
            out[i] = ti.cast(2, dtype) * v[i]

    @ti.kernel
    def overwrite():
        for i in range(n):
            v[i] = ti.Vector([i, i + 1, i + 2], dt=dtype)
            out[i] = ti.cast(2, dtype) * v[i]

    expected = np.arange(n)[:, None] + np.arange(3)
    v.fill(77)
    overwrite()
    np.testing.assert_array_equal(v.to_numpy(), expected)
    np.testing.assert_array_equal(out.to_numpy(), 2 * expected)
    update()
    np.testing.assert_array_equal(v.to_numpy(), expected + 1)
    np.testing.assert_array_equal(out.to_numpy(), 2 * (expected + 1))
    assert _storage_loads(tmp_path / "update", update) == 3
    assert _storage_loads(tmp_path / "overwrite", overwrite) == 3


@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_matrix_reload(tmp_path):
    n = 65
    m = ti.Matrix.field(2, 3, ti.i32, n)
    out = ti.Matrix.field(2, 3, ti.i32, n)

    @ti.kernel
    def forward_matrix():
        for i in range(n):
            m[i] = m[i] + ti.Matrix([[i, i + 1, i + 2], [i + 3, i + 4, i + 5]])
            out[i] = m[i] + 7

    m.fill(5)
    forward_matrix()
    expected = 5 + np.arange(n)[:, None, None] + np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(m.to_numpy(), expected)
    np.testing.assert_array_equal(out.to_numpy(), expected + 7)
    assert _storage_loads(tmp_path, forward_matrix) == 6


@pytest.mark.parametrize("effect", ["offset", "branch", "component", "atomic", "loop"])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_tensor_reuse_boundaries(effect):
    n = 257
    v = ti.Vector.field(2, ti.i32, 2 * n)
    out = ti.Vector.field(2, ti.i32, n)

    @ti.kernel
    def update():
        for i in range(n):
            v[i] = v[i] + ti.Vector([i + 7, i + 8])
            if ti.static(effect == "offset"):
                out[i] = v[i + n]
            else:
                if ti.static(effect == "branch"):
                    if i & 1:
                        v[i] = ti.Vector([17, 23])
                elif ti.static(effect == "component"):
                    v[i][i & 1] = 42
                elif ti.static(effect == "atomic"):
                    ti.atomic_add(v[i][0], 3)
                else:
                    for j in range(3):
                        v[i] = v[i] + 1
                out[i] = v[i]

    v.fill(-7)
    update()
    a = np.arange(n)
    expected = np.stack([a, a + 1], axis=1)
    if effect == "branch":
        expected[1::2] = [17, 23]
    elif effect == "component":
        expected[a, a & 1] = 42
    elif effect == "atomic":
        expected[:, 0] += 3
    elif effect == "loop":
        expected += 3
    np.testing.assert_array_equal(out.to_numpy(), -7 if effect == "offset" else expected)
    np.testing.assert_array_equal(v.to_numpy()[:n], expected)


@pytest.mark.parametrize("dtype", [ti.i32, ti.f32])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_unrolled_dense_reads_across_independent_atomics(tmp_path, dtype):
    n = 257
    src = ti.Vector.field(3, dtype, n)
    grid = ti.Vector.field(3, dtype, n)
    a = np.arange(3 * n, dtype=np.int32).reshape(n, 3) % 7

    @ti.kernel
    def scatter():
        for i in range(n):
            for j in ti.static(range(5)):
                grid[(i + j) % n] += src[i] * ti.cast(j + 1, dtype)

    for seed in (0, 13):
        src.from_numpy((a + seed).astype(np.float32 if dtype == ti.f32 else np.int32))
        grid.fill(0)
        scatter()
        expected = sum((j + 1) * np.roll(a + seed, j, axis=0) for j in range(5))
        np.testing.assert_array_equal(grid.to_numpy(), expected)
    # One load per source lane. Each destination still gets its own update.
    assert _storage_loads(tmp_path, scatter) == 3


@pytest.mark.parametrize("effect", ["store", "atomic", "component", "branch", "loop", "index"])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_unrolled_dense_reads_invalidation(effect):
    n = 257
    v = ti.Vector.field(2, ti.i32, n * 2)
    out = ti.Vector.field(2, ti.i32, n)

    @ti.kernel
    def update():
        for i in range(n):
            first = v[i]
            if ti.static(effect == "store"):
                v[i] = ti.Vector([3, 4])
            elif ti.static(effect == "atomic"):
                ti.atomic_add(v[i % n][1], 9)
            elif ti.static(effect == "component"):
                v[i][i & 1] = 4
            elif ti.static(effect == "branch"):
                if i & 1:
                    v[i] = ti.Vector([7, 8])
            elif ti.static(effect == "loop"):
                for j in range(2):
                    v[i][0] += 1
            if ti.static(effect == "index"):
                out[i] = first + v[i + n]
            else:
                out[i] = first + v[i]

    src = np.arange(4 * n, dtype=np.int32).reshape(2 * n, 2)
    v.from_numpy(src)
    update()
    expected = src[:n].copy()
    if effect == "store":
        expected[:] = [3, 4]
    elif effect == "atomic":
        expected[:, 1] += 9
    elif effect == "component":
        expected[np.arange(n), np.arange(n) & 1] = 4
    elif effect == "branch":
        expected[1::2] = [7, 8]
    elif effect == "loop":
        expected[:, 0] += 2
    else:
        expected = src[n:]
    np.testing.assert_array_equal(out.to_numpy(), src[:n] + expected)


@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_scalar_read_across_store(tmp_path):
    n = 257
    src, other, out = (ti.field(ti.i32, n) for _ in range(3))

    @ti.kernel
    def copy():
        for i in range(n):
            other[i] = src[i] + 1
            out[i] = src[i] - 1

    a = np.arange(n, dtype=np.int32)
    src.from_numpy(a)
    copy()
    np.testing.assert_array_equal(other.to_numpy(), a + 1)
    np.testing.assert_array_equal(out.to_numpy(), a - 1)
    assert _storage_loads(tmp_path, copy) == 1
