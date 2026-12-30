import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.math import vec4
from tests import test_utils


@test_utils.test(arch=ti.cpu, default_cpu_block_dim=8)
def test_cpu_workgroup_partial_range_and_live_local():
    @ti.kernel
    def exchange(begin: ti.i32, end: ti.i32, out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(begin, end):
            lane = ti.simt.block.thread_idx()
            offset = ti.simt.block.global_thread_idx()
            scratch = ti.simt.block.SharedArray((8,), ti.i32)
            value = offset
            if lane % 2:
                value += 17
            scratch[lane] = value
            ti.simt.block.mem_sync()
            ti.simt.block.sync()
            value += scratch[(lane + 1) % ti.min(8, end - (i - lane))]
            ti.simt.block.sync()
            out[i] = value

    for begin, end in ((3, 94), (2, 3), (7, 7)):
        out = np.full(100, -1, dtype=np.int32)
        exchange(begin, end, out)
        expected = np.full_like(out, -1)
        for start in range(begin, end, 8):
            size = min(8, end - start)
            lanes = np.arange(size)
            values = start - begin + lanes + (lanes % 2) * 17
            expected[start:start + size] = values + np.roll(values, -1)
        np.testing.assert_array_equal(out, expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_workgroup_prefix_keeps_partial_group_and_live_lanes():
    @ti.kernel
    def update(dst: ti.types.ndarray(ti.i32, 1)):
        ti.loop_config(block_dim=32)
        for i in range(dst.shape[0]):
            lane = ti.simt.block.thread_idx()
            scratch = ti.simt.block.SharedArray((32,), ti.i32)
            scratch[lane] = i
            ti.simt.block.sync()
            if ti.lang.ops.cmp_lt(lane, 8):
                scratch[lane] += 10
            ti.simt.block.sync()
            saved = scratch[lane]
            if ti.lang.ops.cmp_lt(lane, 4):
                scratch[lane] += 1
            ti.simt.block.sync()
            dst[i] = saved + scratch[lane]

    for n in (3, 32, 35, 64):
        dst = ti.ndarray(ti.i32, n)
        update(dst)
        indices = np.arange(n)
        lanes = indices % 32
        np.testing.assert_array_equal(dst.to_numpy(), 2 * indices + 20 * (lanes < 8) + (lanes < 4))


@test_utils.test(arch=ti.cpu)
def test_cpu_workgroup_rejects_divergent_barrier():
    @ti.kernel
    def divergent(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=8)
        for i in range(data.shape[0]):
            if data[i] > 0:
                ti.simt.block.sync()
            data[i] = i

    with pytest.raises(RuntimeError, match="convergent top-level phases"):
        divergent(np.zeros(16, dtype=np.int32))


@test_utils.test(arch=ti.cpu)
def test_cpu_workgroup_requires_inlined_helper():
    @ti.real_func
    def lane() -> ti.i32:
        return ti.simt.block.thread_idx()

    @ti.kernel
    def run(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(data.shape[0]):
            data[i] = lane()

    with pytest.raises(ti.TaichiCompilationError, match="enclosing kernel range"):
        run(np.zeros(16, dtype=np.int32))


@test_utils.test(arch=[ti.cuda])
def test_large_shared_array():
    block_dim = 128
    nBlocks = 64
    N = nBlocks * block_dim
    v_arr = np.random.randn(N).astype(np.float32)
    d_arr = np.random.randn(N).astype(np.float32)
    a_arr = np.zeros(N).astype(np.float32)
    reference = np.zeros(N).astype(np.float32)

    @ti.kernel
    def calc(
        v: ti.types.ndarray(ndim=1),
        d: ti.types.ndarray(ndim=1),
        a: ti.types.ndarray(ndim=1),
    ):
        for i in range(N):
            acc = 0.0
            v_val = v[i]
            for j in range(N):
                acc += v_val * d[j]
            a[i] = acc

    @ti.kernel
    def calc_shared_array(
        v: ti.types.ndarray(ndim=1),
        d: ti.types.ndarray(ndim=1),
        a: ti.types.ndarray(ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(nBlocks * block_dim):
            tid = i % block_dim
            pad = ti.simt.block.SharedArray((49152 // 4,), ti.f32)
            acc = 0.0
            v_val = v[i]
            for k in range(nBlocks):
                pad[tid] = d[k * block_dim + tid]
                ti.simt.block.sync()
                for j in range(block_dim):
                    acc += v_val * pad[j]
                ti.simt.block.sync()
            a[i] = acc

    calc(v_arr, d_arr, reference)
    calc_shared_array(v_arr, d_arr, a_arr)
    assert np.allclose(reference, a_arr)


@pytest.mark.parametrize("shared_bytes", [49148, 49152])
@test_utils.test(arch=[ti.cuda])
def test_cuda_shared_array_boundaries(shared_bytes):
    block_dim = 64
    num_blocks = 4
    size = block_dim * num_blocks
    num_elements = shared_bytes // 4

    @ti.kernel
    def touch_last_element(out: ti.types.ndarray()):
        ti.loop_config(block_dim=block_dim)
        for i in range(size):
            shared = ti.simt.block.SharedArray((num_elements,), ti.i32)
            lane = i % block_dim
            if lane == 0:
                shared[num_elements - 1] = i // block_dim + 17
            ti.simt.block.sync()
            out[i] = shared[num_elements - 1]

    out = ti.ndarray(ti.i32, shape=size)
    touch_last_element(out)
    expected = np.repeat(
        np.arange(17, 17 + num_blocks, dtype=np.int32), block_dim
    )
    assert np.array_equal(out.to_numpy(), expected)


@test_utils.test(arch=[ti.cuda])
def test_cuda_shared_array_graph_replay():
    block_dim = 64
    num_blocks = 4
    size = block_dim * num_blocks
    num_elements = 49152 // 4

    @ti.kernel
    def prime_shared_type(out: ti.types.ndarray()):
        ti.loop_config(block_dim=block_dim)
        for i in range(size):
            shared = ti.simt.block.SharedArray((num_elements,), ti.i32)
            lane = i % block_dim
            if lane == 0:
                shared[num_elements - 1] = i // block_dim + 19
            ti.simt.block.sync()
            out[i] = shared[num_elements - 1]

    @ti.kernel
    def touch_last_element(out: ti.types.ndarray()):
        ti.loop_config(block_dim=block_dim)
        for i in range(size):
            shared = ti.simt.block.SharedArray((num_elements,), ti.i32)
            lane = i % block_dim
            if lane == 0:
                shared[num_elements - 1] = i // block_dim + 23
            ti.simt.block.sync()
            out[i] = shared[num_elements - 1]

    # Compile an ordinary kernel first. CUDA lowering must not mutate the
    # interned TensorType shared by the independently compiled Graph kernel.
    out = ti.ndarray(ti.i32, shape=size)
    prime_shared_type(out)
    expected = np.repeat(
        np.arange(19, 19 + num_blocks, dtype=np.int32), block_dim
    )
    assert np.array_equal(out.to_numpy(), expected)

    out_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(touch_last_element, out_arg)
    graph = builder.compile()
    graph.execution_stats()

    for offset in (0, 11):
        out.fill(offset)
        graph.run({"out": out})
        expected = np.repeat(
            np.arange(23, 23 + num_blocks, dtype=np.int32), block_dim
        )
        assert np.array_equal(out.to_numpy(), expected)
    assert graph.execution_stats().execution_path == "cuda_exact_replay"


@pytest.mark.parametrize("num_elements", [49152 // 4 + 1, 65536 // 4])
@test_utils.test(arch=[ti.cuda])
def test_shared_array_rejects_dynamic_cuda_allocation(num_elements):
    @ti.kernel
    def too_large(out: ti.types.ndarray()):
        ti.loop_config(block_dim=64)
        for i in range(64):
            shared = ti.simt.block.SharedArray((num_elements,), ti.i32)
            if i == 0:
                shared[num_elements - 1] = i
            ti.simt.block.sync()
            out[i] = shared[num_elements - 1]

    out = ti.ndarray(ti.i32, shape=64)
    with pytest.raises(
        RuntimeError,
        match=r"48 KiB.*IMA",
    ):
        too_large(out)


@test_utils.test(arch=[ti.cuda, ti.vulkan, ti.amdgpu])
def test_multiple_shared_array():
    block_dim = 128
    nBlocks = 64
    N = nBlocks * block_dim * 4
    v_arr = np.random.randn(N).astype(np.float32)
    d_arr = np.random.randn(N).astype(np.float32)
    a_arr = np.zeros(N).astype(np.float32)
    reference = np.zeros(N).astype(np.float32)

    @ti.kernel
    def calc(
        v: ti.types.ndarray(ndim=1),
        d: ti.types.ndarray(ndim=1),
        a: ti.types.ndarray(ndim=1),
    ):
        for i in range(N):
            acc = 0.0
            v_val = v[i]
            for j in range(N):
                acc += v_val * d[j]
            a[i] = acc

    @ti.kernel
    def calc_shared_array(
        v: ti.types.ndarray(ndim=1),
        d: ti.types.ndarray(ndim=1),
        a: ti.types.ndarray(ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(nBlocks * block_dim * 4):
            tid = i % block_dim
            pad0 = ti.simt.block.SharedArray((block_dim,), ti.f32)
            pad1 = ti.simt.block.SharedArray((block_dim,), ti.f32)
            pad2 = ti.simt.block.SharedArray((block_dim,), ti.f32)
            pad3 = ti.simt.block.SharedArray((block_dim,), ti.f32)
            acc = 0.0
            v_val = v[i]
            for k in range(nBlocks):
                pad0[tid] = d[k * block_dim * 4 + tid]
                pad1[tid] = d[k * block_dim * 4 + block_dim + tid]
                pad2[tid] = d[k * block_dim * 4 + 2 * block_dim + tid]
                pad3[tid] = d[k * block_dim * 4 + 3 * block_dim + tid]
                ti.simt.block.sync()
                for j in range(block_dim):
                    acc += v_val * pad0[j]
                    acc += v_val * pad1[j]
                    acc += v_val * pad2[j]
                    acc += v_val * pad3[j]
                ti.simt.block.sync()
            a[i] = acc

    calc(v_arr, d_arr, reference)
    calc_shared_array(v_arr, d_arr, a_arr)
    assert np.allclose(reference, a_arr, rtol=1e-4)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan, ti.amdgpu])
def test_shared_array_atomics():
    N = 256
    block_dim = 32

    @ti.kernel
    def atomic_test(out: ti.types.ndarray()):
        ti.loop_config(block_dim=block_dim)
        for i in range(N):
            tid = i % block_dim
            val = tid
            sharr = ti.simt.block.SharedArray((block_dim,), ti.i32)
            sharr[tid] = val
            ti.simt.block.sync()
            sharr[0] += val
            ti.simt.block.sync()
            out[i] = sharr[tid]

    arr = ti.ndarray(ti.i32, (N))
    atomic_test(arr)
    ti.sync()
    sum = block_dim * (block_dim - 1) // 2
    assert arr[0] == sum
    assert arr[32] == sum
    assert arr[128] == sum
    assert arr[224] == sum


@test_utils.test(arch=[ti.cuda])
def test_shared_array_tensor_type():
    data_type = vec4
    block_dim = 16
    N = 64

    y = ti.Vector.field(4, dtype=ti.f32, shape=(block_dim))

    @ti.kernel
    def test():
        ti.loop_config(block_dim=block_dim)
        for i in range(N):
            tid = i % block_dim
            val = ti.Vector([1.0, 2.0, 3.0, 4.0])

            shared_mem = ti.simt.block.SharedArray((block_dim), data_type)
            shared_mem[tid] = val
            ti.simt.block.sync()

            y[tid] += shared_mem[tid]

    test()
    assert (y.to_numpy()[0] == [4.0, 8.0, 12.0, 16.0]).all()


@test_utils.test(arch=[ti.cuda], debug=True)
def test_shared_array_matrix():
    @ti.kernel
    def foo():
        for x in range(10):
            shared = ti.simt.block.SharedArray((10,), dtype=ti.math.vec3)
            shared[x] = ti.Vector([x + 1, x + 2, x + 3])
            assert shared[x].z == x + 3
            assert (shared[x] == ti.Vector([x + 1, x + 2, x + 3])).all()

            print(shared[x].z)
            print(shared[x])

    foo()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_shared_array_rejects_serial_scope():
    @ti.kernel
    def invalid(out: ti.types.ndarray()):
        shared = ti.simt.block.SharedArray((1,), ti.i32)
        for i in range(out.shape[0]):
            shared[0] = i
            ti.simt.block.sync()
            out[i] = shared[0]

    out = ti.ndarray(ti.i32, shape=8)
    with pytest.raises(
        ti.TaichiCompilationError,
        match="SharedArray must be declared inside a parallel Taichi range-for loop",
    ):
        invalid(out)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_shared_array_rejects_serialized_range():
    @ti.kernel
    def invalid():
        ti.loop_config(serialize=True)
        for i in range(8):
            shared = ti.simt.block.SharedArray((1,), ti.i32)
            shared[0] = i

    with pytest.raises(
        ti.TaichiCompilationError,
        match="SharedArray must be declared inside a parallel Taichi range-for loop",
    ):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_shared_array_in_inlined_function_keeps_range_scope():
    block_dim = 32
    size = block_dim * 4

    @ti.func
    def exchange_block_value(i):
        shared = ti.simt.block.SharedArray((1,), ti.i32)
        lane = i % block_dim
        if lane == 0:
            shared[0] = i // block_dim
        ti.simt.block.sync()
        return shared[0]

    @ti.kernel
    def valid(out: ti.types.ndarray()):
        ti.loop_config(block_dim=block_dim)
        for i in range(size):
            out[i] = exchange_block_value(i)

    out = ti.ndarray(ti.i32, shape=size)
    valid(out)
    expected = np.repeat(np.arange(size // block_dim, dtype=np.int32), block_dim)
    assert np.array_equal(out.to_numpy(), expected)


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_shared_array_scope_rejected_by_aot_and_graph():
    @ti.kernel
    def invalid_aot():
        shared = ti.simt.block.SharedArray((1,), ti.i32)
        for i in range(8):
            shared[0] = i
            ti.simt.block.sync()

    module = ti.aot.Module()
    with pytest.raises(
        SyntaxError,
        match="SharedArray must be declared inside a parallel Taichi range-for loop",
    ):
        module.add_kernel(invalid_aot)

    @ti.kernel
    def invalid_graph():
        shared = ti.simt.block.SharedArray((1,), ti.i32)
        for i in range(8):
            shared[0] = i
            ti.simt.block.sync()

    builder = ti.graph.GraphBuilder()
    # Dispatch can already lower the kernel to inspect its task manifest.
    with pytest.raises(
        SyntaxError,
        match="SharedArray must be declared inside a parallel Taichi range-for loop",
    ):
        builder.dispatch(invalid_graph)
        builder.compile()
