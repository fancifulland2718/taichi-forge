import numpy as np
import pytest
from pytest import approx

import taichi_forge as ti
from tests import test_utils

OP_ADD = 0
OP_MIN = 1
OP_MAX = 2
OP_AND = 3
OP_OR = 4
OP_XOR = 5

ti_ops = {
    OP_ADD: ti.atomic_add,
    OP_MIN: ti.atomic_min,
    OP_MAX: ti.atomic_max,
    OP_AND: ti.atomic_and,
    OP_OR: ti.atomic_or,
    OP_XOR: ti.atomic_xor,
}

np_ops = {
    OP_ADD: np.sum,
    OP_MIN: lambda a: a.min(),
    OP_MAX: lambda a: a.max(),
    OP_AND: np.bitwise_and.reduce,
    OP_OR: np.bitwise_or.reduce,
    OP_XOR: np.bitwise_xor.reduce,
}


def _test_reduction_single(dtype, criterion, op):
    N = 1024 * 1024
    if (
        ti.lang.impl.current_cfg().arch == ti.opengl
        or ti.lang.impl.current_cfg().arch == ti.vulkan
        or ti.lang.impl.current_cfg().arch == ti.metal
        or ti.lang.impl.current_cfg().arch == ti.gles
        or ti.lang.impl.current_cfg().arch == ti.dx11
    ) and dtype == ti.f32:
        # OpenGL/Vulkan are not capable of such large number in its float32...
        N = 1024 * 16

    a = ti.field(dtype, shape=N)
    tot = ti.field(dtype, shape=())

    if dtype in [ti.f32, ti.f64]:

        @ti.kernel
        def fill():
            for i in a:
                a[i] = i + 0.5

    else:

        @ti.kernel
        def fill():
            for i in a:
                a[i] = i + 1

    ti_op = ti_ops[op]

    @ti.kernel
    def reduce():
        for i in a:
            ti_op(tot[None], a[i])

    @ti.kernel
    def reduce_tmp() -> dtype:
        s = ti.zero(tot[None]) if op == OP_ADD or op == OP_XOR else a[0]
        for i in a:
            ti_op(s, a[i])
        return s

    fill()
    tot[None] = 0 if op in [OP_ADD, OP_XOR] else a[0]
    reduce()
    tot2 = reduce_tmp()

    np_arr = a.to_numpy()
    ground_truth = np_ops[op](np_arr)

    assert criterion(tot[None], ground_truth)
    assert criterion(tot2, ground_truth)


@pytest.mark.parametrize("op", [OP_ADD, OP_MIN, OP_MAX, OP_AND, OP_OR, OP_XOR])
@test_utils.test()
def test_reduction_single_i32(op):
    _test_reduction_single(ti.i32, lambda x, y: int(x) % 2**32 == int(y) % 2**32, op)


@pytest.mark.parametrize("op", [OP_ADD])
@test_utils.test(exclude=[ti.opengl, ti.gles])
def test_reduction_single_u32(op):
    _test_reduction_single(ti.u32, lambda x, y: int(x) % 2**32 == int(y) % 2**32, op)


@pytest.mark.parametrize("op", [OP_ADD, OP_MIN, OP_MAX])
@test_utils.test()
def test_reduction_single_f32(op):
    _test_reduction_single(ti.f32, lambda x, y: x == approx(y, 3e-4), op)


@pytest.mark.parametrize("op", [OP_ADD])
@test_utils.test(require=ti.extension.data64)
def test_reduction_single_i64(op):
    _test_reduction_single(ti.i64, lambda x, y: int(x) % 2**64 == int(y) % 2**64, op)


@pytest.mark.parametrize("op", [OP_ADD])
@test_utils.test(exclude=[ti.opengl, ti.gles], require=ti.extension.data64)
def test_reduction_single_u64(op):
    _test_reduction_single(ti.u64, lambda x, y: int(x) % 2**64 == int(y) % 2**64, op)


@pytest.mark.parametrize("op", [OP_ADD])
@test_utils.test(require=ti.extension.data64)
def test_reduction_single_f64(op):
    _test_reduction_single(ti.f64, lambda x, y: x == approx(y, 1e-12), op)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], require=ti.extension.data64)
def test_mixed_dtype_global_reduction_tls_layout():
    total_f32 = ti.field(ti.f32, shape=())
    total_f64 = ti.field(ti.f64, shape=())

    @ti.kernel
    def reduce():
        for i in range(1024):
            # Keep f32 first: the unoptimized 4-byte/8-byte layout needs 16
            # bytes, while the guarded size-descending candidate needs 12.
            total_f32[None] += ti.cast(i, ti.f32)
            total_f64[None] += ti.cast(i, ti.f64) * 0.5

    reduce()

    expected = 1024 * 1023 // 2
    assert total_f32[None] == expected
    assert total_f64[None] == expected * 0.5


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_mixed_scalar_tensor_reduction_tls_layout():
    total = ti.field(ti.i32, shape=())

    @ti.kernel
    def reduce() -> ti.types.vector(2, ti.i32):
        local = ti.Vector([0, 0])
        for _ in range(64):
            # The global scalar slot is collected before the 8-byte tensor
            # temporary: the old 4+8 layout needs 16 bytes, the candidate 12.
            total[None] += 1
            local += ti.Vector([1, 2])
        return local

    result = reduce()

    assert total[None] == 64
    assert tuple(result) == (64, 128)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_local_fp32_reductions():
    n = 4096
    x = ti.field(ti.f32, shape=n)
    x.from_numpy(np.arange(n, dtype=np.float32) - 2048)

    @ti.kernel
    def parallel_sum() -> ti.f32:
        total = 0.0
        for i in range(n):
            total += x[i]
        return total

    @ti.kernel
    def parallel_min() -> ti.f32:
        low = 1e10
        for i in range(n):
            ti.atomic_min(low, x[i])
        return low

    @ti.kernel
    def statistics() -> ti.types.vector(3, ti.f32):
        total, high, low = 0.0, -1e10, 1e10
        for i in range(n):
            total += x[i]
            ti.atomic_max(high, x[i])
            ti.atomic_min(low, x[i])
        return ti.Vector([total, high, low])

    @ti.kernel
    def wide_sum() -> ti.f64:
        total = ti.f64(0.0)
        for i in range(n):
            total += ti.f64(x[i])
        return total

    @ti.kernel
    def serial_sum() -> ti.f32:
        total = 0.0
        ti.loop_config(serialize=True)
        for i in range(n):
            total += x[i]
        return total

    assert wide_sum() == -2048
    assert serial_sum() == -2048
    assert parallel_sum() == -2048
    assert parallel_min() == -2048
    np.testing.assert_array_equal(statistics().to_numpy(), [-2048, 2047, -2048])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_stable_numerics():
    from taichi_forge.examples.algorithm import stable_numerics as example

    x = np.array([4097], dtype=np.float32)
    assert example.widen_after_square(x[0]) == 16785408
    assert example.residual_sum_squares(x) == 16785409
    # The sum also needs more than 24 significant bits.
    pair = np.array([4096, 1], dtype=np.float32)
    assert example.residual_sum_squares(pair) == 16777217
    cases = [
        ((0, 0, 0), 0, (0, 0, 0), 0),
        ((3, 4, 0), 5, (0.6, 0.8, 0), 1),
        ((2.6e-21, 0, 0), 2.6e-21, (1, 0, 0), 1),
    ]
    for n, ref_length, ref_direction, ref_valid in cases:
        length, direction, valid = example.normalize(ti.Vector(n, dt=ti.f32))
        assert valid == ref_valid
        assert length == approx(ref_length, rel=2e-6, abs=0.0)
        np.testing.assert_allclose(
            direction.to_numpy(), ref_direction, rtol=2e-6, atol=0.0
        )
    diff = example.coordinate_differences(2**30 + 1, 2**30)
    np.testing.assert_array_equal(diff.to_numpy(), [0, 1])
    assert example.coordinate_differences(2**31 - 1, -(2**31))[1] == 2**32


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], saturating_grid_dim=7)
def test_dynamic_range_reduction_empty_blocks_and_partial_tail():
    bounds = ti.field(ti.i32, shape=2)
    total = ti.field(ti.f32, shape=())
    minimum = ti.field(ti.i32, shape=())
    maximum = ti.field(ti.i32, shape=())

    @ti.kernel
    def reduce():
        ti.loop_config(block_dim=64)
        for i in range(bounds[0], bounds[1]):
            total[None] += ti.cast(i % 7, ti.f32)
            ti.atomic_min(minimum[None], i)
            ti.atomic_max(maximum[None], i)

    # One compiled device-bound loop visits empty/reversed ranges, partial
    # warps/blocks, and a range requiring several grid-stride iterations.
    # Nonzero initial values must survive empty blocks and repeated calls.
    for begin, count in [(-37, 0), (11, -1), (-37, 31), (5, 257), (-19, 4097)]:
        bounds.from_numpy(np.array([begin, begin + count], dtype=np.int32))
        total[None] = 13.0
        minimum[None] = 10000
        maximum[None] = -10000
        reduce()
        reduce()
        values = list(range(begin, begin + count))
        assert total[None] == 13.0 + 2 * sum(i % 7 for i in values)
        assert minimum[None] == min([10000, *values])
        assert maximum[None] == max([-10000, *values])


@test_utils.test()
def test_reduction_different_scale():
    @ti.kernel
    def func(n: ti.template()) -> ti.i32:
        x = 0
        for i in range(n):
            ti.atomic_add(x, 1)
        return x

    # 10 and 60 since OpenGL TLS stride size = 32
    # 1024 and 100000 since OpenGL max threads per group ~= 1792
    for n in [1, 10, 60, 1024, 100000]:
        assert n == func(n)


@test_utils.test()
def test_reduction_non_full_warp():
    @ti.kernel
    def test() -> ti.i32:
        hit_time = 1
        ti.loop_config(block_dim=8)
        for i in range(8):
            ti.atomic_min(hit_time, 1)
        return hit_time

    assert test() == 1


@test_utils.test()
def test_reduction_ndarray():
    @ti.kernel
    def reduce(a: ti.types.ndarray()) -> ti.i32:
        s = 0
        for i in a:
            ti.atomic_add(s, a[i])
            ti.atomic_sub(s, 2)
        return s

    n = 1024
    x = np.ones(n, dtype=np.int32)
    assert reduce(x) == -n
