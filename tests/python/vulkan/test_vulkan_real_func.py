import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True)
def test_spirv_real_func_nested_singleton_axis():
    values = ti.field(ti.i32)
    grid = ti.root.pointer(ti.ij, (3, 7))
    grid.bitmasked(ti.ij, (4, 8)).bitmasked(ti.ij, (2, 1)).place(values)

    @ti.real_func
    def put(i: ti.i32, j: ti.i32):
        values[i, j] = i + j

    @ti.kernel
    def write():
        put(7, 0)
        put(23, 55)

    @ti.kernel
    def checksum() -> ti.i32:
        result = 0
        for i, j in values:
            result += values[i, j] * (i * 101 + j)
        return result

    for _ in range(2):
        write()
        assert checksum() == 7 * 707 + 78 * (23 * 101 + 55)
        grid.deactivate_all()
        assert checksum() == 0


@pytest.mark.parametrize("library", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_explicit_real_func_values(library):
    ti.init(arch=ti.vulkan, jit_function_library=library, enable_fallback=False, offline_cache=False)

    @ti.real_func
    def twice(x: ti.f32) -> ti.f32:
        return x + x

    @ti.real_func
    def tagged(x: ti.math.vec2, bias: ti.f32) -> tuple[ti.f32, ti.i32]:
        if x[0] < 0:
            return twice(x[0]) + bias, -1
        return twice(x[1]) - bias, 1

    data = ti.field(ti.f32, shape=4)
    tag = ti.field(ti.i32, shape=4)

    @ti.kernel
    def run():
        for i in range(4):
            data[i] = twice(ti.cast(i + 1, ti.f32))

    @ti.kernel
    def pairs():
        for i in range(4):
            data[i], tag[i] = tagged(ti.math.vec2(i - 2, i + 1), 0.5)

    run()
    np.testing.assert_array_equal(data.to_numpy(), [2, 4, 6, 8])
    pairs()
    np.testing.assert_array_equal(data.to_numpy(), [-3.5, -1.5, 5.5, 7.5])
    np.testing.assert_array_equal(tag.to_numpy(), [-1, -1, 1, 1])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_matrix_f64():
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    mat = ti.types.matrix(2, 2, ti.f64)

    @ti.real_func
    def twice(x: mat) -> mat:
        return x + x

    @ti.kernel
    def run(x: ti.f64) -> mat:
        return twice(mat([[x, -x], [x + 2, x - 2]]))

    x = 1.0 + 2.0**-36
    np.testing.assert_array_equal(run(x).to_numpy(), 2 * np.array([[x, -x], [x + 2, x - 2]]))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_dense_field_and_atomic_effects():
    x = ti.field(ti.i32, shape=64)
    y = ti.field(ti.i32, shape=64)
    total = ti.field(ti.i32, shape=())

    @ti.real_func
    def read(i: ti.i32) -> ti.i32:
        return x[i] * 3

    @ti.real_func
    def update(i: ti.i32):
        y[i] = read(i)
        ti.atomic_add(total[None], y[i])

    @ti.kernel
    def run():
        for i in range(64):
            update(i)

    for start in (0, 17):
        values = np.arange(64, dtype=np.int32) + start
        x.from_numpy(values)
        total[None] = 0
        run()
        np.testing.assert_array_equal(y.to_numpy(), values * 3)
        assert total[None] == values.sum() * 3


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_while_break_continue():
    @ti.real_func
    def scan(n: ti.i32) -> ti.i32:
        j, s = n, 0
        while j > 0:
            j -= 1
            if j % 2 == 0:
                continue
            if j <= 4:
                break
            s += j
        return s

    @ti.kernel
    def run(dst: ti.types.ndarray(ti.i32, ndim=1)):
        for i in range(dst.shape[0]):
            dst[i] = scan(i)

    values = np.zeros(256, dtype=np.int32)
    run(values)
    np.testing.assert_array_equal(values, [sum(range(5, i, 2)) for i in range(256)])


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_workgroup_storage():
    @ti.real_func
    def exchange(i: ti.i32) -> ti.i32:
        a = ti.simt.block.SharedArray(32, ti.i32)
        lane = ti.simt.block.thread_idx()
        a[lane] = i
        ti.simt.block.sync()
        value = a[31 - lane]
        ti.simt.block.sync()
        return value

    @ti.kernel
    def run(dst: ti.types.ndarray(ti.i32, ndim=1)):
        ti.loop_config(block_dim=32)
        for i in range(256):
            dst[i] = exchange(i) + exchange(i + 3)

    values = np.zeros(256, dtype=np.int32)
    run(values)
    expected = np.arange(256).reshape(-1, 32)[:, ::-1].flatten()
    np.testing.assert_array_equal(values, expected * 2 + 3)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_tail_return():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def fold(a: arr, n: ti.i32, x: ti.i32, y: ti.i32) -> ti.i32:
        if n <= 0:
            return x - y
        return fold(a, n - 1, y + a[n - 1], x)

    @ti.kernel
    def run(a: arr) -> ti.i32:
        return fold(a, a.shape[0], 7, 2)

    for size in (1, 2, 65, 4096):
        a = np.arange(size, dtype=np.int32)
        x, y = 7, 2
        for v in reversed(a):
            x, y = y + v, x
        assert run(a) == x - y


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_tail_return_preserves_result_order():
    @ti.real_func
    def swap(n: ti.i32, x: ti.i32, y: ti.i32) -> tuple[ti.i32, ti.i32]:
        if n <= 0:
            return x, y
        return swap(n - 1, y, x)

    @ti.kernel
    def run(n: ti.i32) -> tuple[ti.i32, ti.i32]:
        return swap(n, 4, 7)

    assert tuple(run(6)) == (4, 7)
    assert tuple(run(7)) == (7, 4)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_mutual_tail_recursion():
    @ti.real_func
    def even(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 1
        return odd(n - 1)

    @ti.real_func
    def odd(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 0
        return even(n - 1)

    @ti.kernel
    def run(n: ti.i32) -> tuple[ti.i32, ti.i32]:
        return even(n), odd(n)

    for n in (0, 1, 7, 4096):
        assert tuple(run(n)) == (1 - n % 2, n % 2)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_mutual_recursion_with_different_parameters():
    @ti.real_func
    def first(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 0
        return second(n - 1, 1)

    @ti.real_func
    def second(n: ti.i32, x: ti.i32) -> ti.i32:
        if n <= 0:
            return x
        return first(n - 1)

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return first(n)

    for n in (0, 1, 4, 7, 4097):
        assert run(n) == n % 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_mixed_tail_calls():
    @ti.real_func
    def walk(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 5
        if n % 1024 == 0:
            return n - walk(n - 1)
        return walk(n - 1)

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return walk(n)

    assert [run(n) for n in (0, 1023, 1024, 4097)] == [5, 5, 1019, 2053]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_mutual_void_and_value():
    @ti.real_func
    def store(a: ti.types.ndarray(ti.i32, 1), n: ti.i32):
        if n <= 0:
            a[0] = 2
            return
        a[0] = value(a, n - 1, 3) + 1

    @ti.real_func
    def value(a: ti.types.ndarray(ti.i32, 1), n: ti.i32, inc: ti.i32) -> ti.i32:
        store(a, n)
        return a[0] + inc

    @ti.kernel
    def run(a: ti.types.ndarray(ti.i32, 1), n: ti.i32) -> ti.i32:
        store(a, n)
        return a[0]

    a = np.zeros(1, np.int32)
    for n in (0, 3, 8, 2):
        assert run(a, n) == 2 + 4 * n


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_replays_independent_steps():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def visit(x: ti.i32, a: arr, n: ti.i32, y: ti.i32) -> ti.i32:
        if n <= 0:
            return y
        value = visit(x + 3, a, n - 1, y - 2)
        a[n - 1] = x - value
        return y + value

    @ti.kernel
    def run(a: arr, n: ti.i32) -> ti.i32:
        return visit(5, a, n, 7)

    for n in (0, 1, 17, 4097):
        a = np.full(n + 1, -1, np.int32)
        expected = a.copy()
        result = 7 - 2 * n
        for i in range(n):
            expected[i] = 5 + 3 * (n - i - 1) - result
            result += 7 - 2 * (n - i - 1)
        assert run(a, n) == result
        np.testing.assert_array_equal(a, expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_replays_stores_in_return_order():
    counter = ti.field(ti.i32, shape=())

    @ti.real_func
    def record(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 0
        value = record(n - 1)
        counter[None] = counter[None] * 10 + n
        return value

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return record(n)

    assert run(4) == 0
    assert counter[None] == 1234
    assert run(0) == 0
    assert counter[None] == 1234


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_void_return_side_effects():
    trace = ti.field(ti.i32, shape=())

    @ti.real_func
    def visit(n: ti.i32):
        if n >= 8:
            return
        trace[None] = trace[None] * 10 + n
        visit(n + 2)
        trace[None] = trace[None] * 10 + n

    @ti.kernel
    def run(n: ti.i32):
        visit(n)

    run(1)
    assert trace[None] == 13577531
    run(9)
    assert trace[None] == 13577531


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_saves_read_across_call():
    field = ti.field(ti.i32, shape=())

    @ti.real_func
    def visit(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 1
        saved = field[None]
        field[None] = n
        previous = visit(n - 1)
        return previous - saved

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return visit(n)

    assert run(4) == -8
    assert field[None] == 1
    assert run(2) == -2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_requires_an_exit_before_unconditional_recursion():
    @ti.real_func
    def visit(n: ti.i32):
        visit(n + 1)

    @ti.kernel
    def run(n: ti.i32):
        visit(n)

    module = ti.aot.Module(ti.vulkan)
    with pytest.raises(RuntimeError, match="recursive real_func has no exit"):
        module.add_kernel(run)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_recursive_integer_reductions():
    @ti.real_func
    def sum_to(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 0
        return n + sum_to(n - 1)

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return sum_to(n)

    @ti.real_func
    def product(n: ti.i32) -> ti.i32:
        if n <= 1:
            return 1
        return product(n - 1) * n

    @ti.real_func
    def parity(n: ti.i32) -> ti.i32:
        if n <= 0:
            return 7
        return 1 ^ parity(n - 1)

    @ti.kernel
    def pair(n: ti.i32) -> tuple[ti.i32, ti.i32]:
        return product(n), parity(n)

    for n in (0, 1, 17, 4096):
        assert run(n) == n * (n + 1) // 2
    assert tuple(pair(7)) == (5040, 6)
    assert tuple(pair(10)) == (3628800, 7)


@test_utils.test(arch=ti.vulkan, offline_cache=False, fast_math=False)
def test_spirv_real_func_ordered_float_reduction():
    @ti.real_func
    def total(n: ti.i32, x: ti.f32) -> ti.f32:
        if n <= 0:
            return 1.0
        return x + total(n - 1, x)

    @ti.kernel
    def run(n: ti.i32) -> ti.f32:
        return total(n, 0.1)

    for n in (0, 1, 19, 4096):
        data = np.full(n + 1, 0.1, np.float32)
        data[0] = 1.0
        assert run(n) == np.cumsum(data, dtype=np.float32)[-1]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_saves_changing_float_argument():
    @ti.real_func
    def total(n: ti.i32, x: ti.f32) -> ti.f32:
        if n <= 0:
            return 1.0
        return x + total(n - 1, x + 1.0)

    @ti.kernel
    def run(n: ti.i32) -> ti.f32:
        return total(n, 0.1)

    # Only x is live on return. The one continuation needs no PC column.
    for n in (1, 4, 64, 65, 257, 1024):
        terms = np.full(n, np.float32(1))
        terms[0] = np.float32(0.1)
        expected = np.float32(1)
        for term in reversed(np.cumsum(terms, dtype=np.float32)):
            expected += term
        assert run(n) == pytest.approx(expected)
    with pytest.raises(RuntimeError, match="real_func stack overflow.*capacity 1024 "):
        run(1025)
        ti.sync()
    assert run(2) == pytest.approx(2.2)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_resumes_with_only_a_depth_counter():
    @ti.real_func
    def visit(n: ti.i32, state: ti.i32) -> ti.i32:
        if n <= 0:
            return state
        # No inverse step is needed. Only the child result survives.
        return 10 - visit(n - 1, state ^ 1)

    @ti.kernel
    def run(n: ti.i32) -> ti.i32:
        return visit(n, 2)

    assert [run(n) for n in (0, 1, 4096, 4097)] == [2, 7, 2, 7]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_resume_with_caller_bindings():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def visit(a: arr, b: arr, n: ti.i32) -> ti.i32:
        if n <= 0:
            return 2
        saved = a[0]
        value = visit(b, a, n - 1)
        a[0] = saved + value + a.shape[0]
        return a[0] - n

    @ti.kernel
    def run(a: arr, b: arr, n: ti.i32) -> ti.i32:
        return visit(a, b, n)

    a, b = np.array([2], np.int32), np.array([5, 9, 9], np.int32)
    result = run(a, b, 3)
    # Innermost a receives 2 + 2 + 1. The outer call must use its saved 2.
    assert (result, a[0], b[0]) == (10, 13, 12)


@pytest.mark.parametrize("matrix", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_preserves_dynamic_local_elements(matrix):
    @ti.real_func
    def visit(n: ti.i32, x: ti.i32) -> ti.i32:
        if n <= 0:
            return 1
        saved = ti.Matrix([[x, x + n], [2 * n, -1]]) if ti.static(matrix) else ti.Vector([x, x + n, 2 * n])
        value = visit(n - 1, n)
        lane = n % 3
        if ti.static(matrix):
            return value + saved[lane // 2, lane % 2]
        else:
            return value + saved[lane]

    @ti.kernel
    def run(a: ti.types.ndarray(ti.i32, 1)):
        for i in a:
            a[i] = visit(i % 8, i)

    a = np.zeros(32, np.int32)
    run(a)
    for i, value in enumerate(a):
        x, expected = i, 1
        for n in range(i % 8, 0, -1):
            expected += (x, x + n, 2 * n)[n % 3]
            x = n
        assert value == expected


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_restores_loop_position_and_guard():
    @ti.real_func
    def count(n: ti.i32) -> ti.i32:
        s = 1
        for i in range(n):
            skip = i % 2 == 0
            sub = count(i)
            if skip:
                continue
            s += sub
            if s > 5:
                break
        return s

    @ti.kernel
    def run(a: ti.types.ndarray(ti.i32, 1)):
        for i in a:
            a[i] = count(i % 9)

    data = np.zeros(32, np.int32)
    run(data)
    np.testing.assert_array_equal(data, np.resize([1, 1, 2, 2, 4, 4, 8, 8, 8], data.shape))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_branching_private_frames():
    @ti.real_func
    def fib(n: ti.i32) -> ti.i32:
        result = n
        if n > 1:
            result = fib(n - 1) + fib(n - 2)
        return result

    @ti.kernel
    def run(a: ti.types.ndarray(ti.i32, 1)):
        for i in a:
            a[i] = fib(i % 11)

    data = np.zeros(128, np.int32)
    run(data)
    np.testing.assert_array_equal(data, np.resize([0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55], data.shape))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_tail_return_exchanges_resources():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def choose(a: arr, b: arr, n: ti.i32) -> ti.i32:
        if n <= 0:
            return a[0]
        return choose(b, a, n - 1)

    @ti.kernel
    def run(a: arr, b: arr, n: ti.i32) -> ti.i32:
        return choose(a, b, n)

    a = np.array([1], dtype=np.int32)
    b = np.array([2], dtype=np.int32)
    for n in (0, 1, 7, 4096):
        assert run(a, b, n) == 1 + n % 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_rotates_descriptors():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def rotate(a: arr, b: arr, c: arr, n: ti.i32) -> ti.i32:
        if n <= 0:
            return a[0]
        return rotate(b, c, a, n - 1)

    @ti.kernel
    def run(a: arr, b: arr, c: arr, n: ti.i32) -> ti.i32:
        return rotate(a, b, c, n)

    arrays = [np.array([i], dtype=np.int32) for i in (11, 15, 19)]
    for n in (0, 1, 2, 3, 4096):
        assert run(*arrays, n) == arrays[n % 3][0]


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_converges_to_aliased_descriptors():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def collapse(a: arr, b: arr, n: ti.i32) -> ti.i32:
        if n <= 0:
            return a[0]
        return collapse(b, b, n - 1)

    @ti.kernel
    def run(a: arr, b: arr) -> ti.i32:
        return collapse(a, b, 4)

    assert run(np.array([1], dtype=np.int32), np.array([2], dtype=np.int32)) == 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_nested_array_bindings():
    arr = ti.types.ndarray(ti.i32, ndim=1)

    @ti.real_func
    def fetch(a: arr, i: ti.i32) -> ti.i32:
        return a[i] * 3 + a.shape[0]

    @ti.real_func
    def move(a: arr, b: arr, i: ti.i32, gain: ti.i32):
        b[i] = fetch(a, i) * gain

    @ti.kernel
    def run(left: arr, right: arr, x: arr, y: arr, gain: ti.i32):
        for i in range(x.shape[0]):
            move(left, x, i, gain)
            move(right, y, i, gain - 1)

    left, right = np.arange(21, dtype=np.int32), np.arange(25, dtype=np.int32) + 5
    x, y = np.zeros(17, np.int32), np.zeros(17, np.int32)
    for a, b, gain in ((left, right, 2), (right, left, 4), (left, left, -1)):
        run(a, b, x, y, gain)
        np.testing.assert_array_equal(x, (a[:17] * 3 + len(a)) * gain)
        np.testing.assert_array_equal(y, (b[:17] * 3 + len(b)) * (gain - 1))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_atomic_array():
    @ti.real_func
    def count(hist: ti.types.ndarray(ti.i32, ndim=1), i: ti.i32):
        ti.atomic_add(hist[i % hist.shape[0]], 1)

    @ti.kernel
    def run(hist: ti.types.ndarray(ti.i32, ndim=1)):
        for i in range(513):
            count(hist, i)

    hist = np.zeros(8, np.int32)
    run(hist)
    np.testing.assert_array_equal(hist, np.bincount(np.arange(513) % 8))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_local_range_and_matrix_argument():
    arr = ti.types.ndarray(ti.i32, ndim=2)

    @ti.real_func
    def project(weights: ti.math.ivec2, a: arr, i: ti.i32) -> ti.i32:
        value = weights[0]
        for j in range(a.shape[1]):
            value += a[i, j] * weights[1]
        return value

    @ti.kernel
    def run(a: arr, b: ti.types.ndarray(ti.i32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = project(ti.math.ivec2(7, 3), a, i)

    for cols in (3, 19):
        a = np.arange(7 * cols, dtype=np.int32).reshape(7, cols)
        b = np.zeros(7, np.int32)
        run(a, b)
        np.testing.assert_array_equal(b, 7 + 3 * a.sum(axis=1))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_texture_sampling_follows_actual_binding():
    sampler = ti.hardware.sampling.SamplerConfig(compare_op="less", min_filter="nearest", mag_filter="nearest")
    depth = ti.Texture(ti.Format.depth32f, (2, 2), sampler=sampler)
    color = ti.Texture(ti.Format.r32f, (2, 2))
    pixels = ti.ndarray(ti.f32, (2, 2))
    pixels.from_numpy(np.full((2, 2), 0.75, np.float32))
    depth.from_ndarray(pixels)
    pixels.from_numpy(np.full((2, 2), 0.25, np.float32))
    color.from_ndarray(pixels)

    @ti.real_func
    def compare(t: ti.types.texture(2)) -> ti.f32:
        return t.sample_compare(ti.Vector([0.25, 0.25]), 0.5)

    @ti.real_func
    def read(t: ti.types.texture(2)) -> ti.f32:
        return t.sample_lod(ti.Vector([0.25, 0.25]), 0.0).x

    @ti.real_func
    def both(a: ti.types.texture(2), b: ti.types.texture(2)) -> ti.f32:
        return compare(b) + read(a)

    @ti.kernel
    def run(a: ti.types.texture(2), b: ti.types.texture(2)) -> ti.f32:
        return both(b, a)

    assert run(depth, color) == 1.25
    with pytest.raises(RuntimeError, match="comparison texture"):
        @ti.kernel
        def conflict(t: ti.types.texture(2)) -> ti.f32:
            return both(t, t)

        conflict(depth)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_spirv_real_func_rejects_storage_view_mismatch():
    @ti.real_func
    def store(t: ti.types.rw_texture(2, fmt=ti.Format.rgba16f)):
        t.store(ti.Vector([0, 0]), ti.Vector([0.0, 0.0, 0.0, 1.0]))

    @ti.kernel
    def run(t: ti.types.rw_texture(2, fmt=ti.Format.rgba32f)):
        store(t)

    with pytest.raises((TypeError, ti.TaichiCompilationError), match="view mismatch"):
        run(ti.Texture(ti.Format.rgba32f, (2, 2)))
