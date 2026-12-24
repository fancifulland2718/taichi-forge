import numpy as np
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_cooperative_scan():
    width = 128
    result = ti.Vector.field(4, ti.i32, shape=256)

    @ti.kernel
    def run():
        ti.loop_config(block_dim=width)
        for i in range(256):
            x = ti.select(i < 141, i % 7, 0)
            p, n = ti.algorithms.workgroup_exclusive_sum(x, width)
            q, m = ti.algorithms.workgroup_exclusive_sum(1, width)
            result[i] = ti.Vector([p, n, q, m])

    run()
    x = np.arange(256) % 7
    x[141:] = 0
    for begin in (0, 128):
        y = x[begin : begin + 128]
        np.testing.assert_array_equal(
            result.to_numpy()[begin : begin + 128],
            np.stack(
                [
                    np.cumsum(y) - y,
                    np.full(128, y.sum()),
                    np.arange(128),
                    np.full(128, 128),
                ],
                axis=1,
            ),
        )


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_reused_integer_prefix():
    # Each block reuses the same workgroup allocation for successive tiles.
    data = np.random.default_rng(7).integers(-9, 10, size=(5, 256), dtype=np.int32)
    data[2, :] = 0
    data[-1, 141:] = 0
    values = ti.field(ti.i32, shape=data.shape)
    values.from_numpy(data)
    result = ti.Vector.field(2, ti.i32, shape=data.shape)

    @ti.kernel
    def scan(width: ti.template()):
        ti.loop_config(block_dim=width)
        for i in range(256):
            for tile in range(5):
                p, n = ti.algorithms.workgroup_exclusive_sum(values[tile, i], width)
                result[tile, i] = ti.Vector([p, n])

    for width in (128, 32):
        scan(width)
        x = data.reshape(-1, width)
        expected = np.stack((x.cumsum(1) - x, x.sum(1, keepdims=True).repeat(width, 1)), axis=-1)
        np.testing.assert_array_equal(result.to_numpy().reshape(-1, width, 2), expected)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_workgroup_prefix_archive(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def scan(raw: ti.types.ndarray(dtype=ti.i32, ndim=1), out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=128)
        for i in range(256):
            for tile in range(3):
                j = tile * 256 + i
                p, n = ti.algorithms.workgroup_exclusive_sum(raw[j], 128)
                out[2 * j], out[2 * j + 1] = p, n

    builder = ti.graph.GraphBuilder()
    builder.dispatch(scan, *[ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("raw", "out")])
    module = ti.aot.Module()
    module.add_graph("scan", builder.compile())
    path = tmp_path / "scan.tcm"
    module.archive(str(path))
    arch = "cuda" if ti.cfg.arch == ti.cuda else "vulkan"
    with Runtime(arch) as runtime, runtime.load_module(str(path)) as loaded:
        with closing(runtime.ndarray("i32", 768)) as x, closing(runtime.ndarray("i32", 1536)) as out:
            with loaded.graph("scan").prepare(dict(raw=x, out=out)) as call:
                for seed in (3, 0, 7):
                    a = np.random.default_rng(seed).integers(-seed, seed + 1, (6, 128), dtype=np.int32)
                    a[-1, 31:] = 0
                    x.write(a.tobytes())
                    call.run()
                    y = np.frombuffer(out.read(), np.int32).reshape(6, 128, 2)
                    np.testing.assert_array_equal(y[:, :, 0], a.cumsum(1) - a)
                    np.testing.assert_array_equal(y[:, :, 1], a.sum(1, keepdims=True).repeat(128, 1))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_reserve_runs():
    values = ti.field(ti.i32, shape=91)
    state = ti.field(ti.i32, shape=2)
    attempted = ti.field(ti.i32, shape=())
    overflow = ti.field(ti.i32, shape=())
    direct = ti.field(ti.i32, shape=512)

    @ti.kernel
    def run():
        for i in range(512):
            n = 2 * (1 + i % 3)
            start = ti.algorithms.device_worklist_reserve(
                values, state, attempted, overflow, 91, n
            )
            if start < 0:
                direct[i] = 1
            else:
                for k in range(n):
                    values[start + k] = i

    values.fill(-1)
    run()
    end = state[0]
    assert 86 <= end <= 90 and state[1] == overflow[None] == 1
    assert attempted[None] == sum(2 * (1 + i % 3) for i in range(512))
    data = values.to_numpy()
    assert np.all(data[end:] == -1)
    ids = np.arange(512)
    counts = 2 * (1 + ids % 3)
    np.testing.assert_array_equal(
        np.bincount(data[:end], minlength=512) + direct.to_numpy() * counts, counts
    )
    for i in np.unique(data[:end]):
        assert np.ptp(np.flatnonzero(data == i)) == counts[i] - 1


@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_ranked_graph():
    cap = 2049
    keys, values = ti.ndarray(ti.i32, cap), ti.ndarray(ti.i32, cap)
    count = ti.ndarray(ti.i32, 1)
    plan = ti.algorithms.prepare_sort(keys, values, count=count, rank_width=16)
    assert plan.report()["merge_passes"] == 8
    b = ti.graph.GraphBuilder()
    b.append_native(plan.record(), admission="auto")
    graph = b.compile()
    x = np.arange(cap, dtype=np.int32) % 11
    x[:5] = [1, 0, 1, 0, 9]
    ids = np.arange(cap, dtype=np.int32)[::-1].copy()
    ids[:5] = [3, 2, 0, 1, 4]
    for n in (4, cap, 129, 0, cap + 1):
        keys.from_numpy(x)
        values.from_numpy(ids)
        count.from_numpy(np.array([n], np.int32))
        graph.run({})
        order = np.arange(cap)
        if n <= cap:
            order[:n] = np.argsort(x[:n], kind="stable")
        np.testing.assert_array_equal(values.to_numpy(), ids[order])
        np.testing.assert_array_equal(keys.to_numpy(), x[order])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_sum():
    values = ti.Vector.field(3, ti.f32, shape=128)

    @ti.kernel
    def run():
        ti.loop_config(block_dim=64)
        for i in range(128):
            x = ti.select(i < 107, i - 48, 0)
            s = ti.algorithms.warp_sum(x, ti.i32)
            p = ti.algorithms.warp_sum(x * 0.25)
            q = ti.algorithms.warp_sum(x * 0.25, ti.f32, False)
            values[i] = ti.Vector([ti.cast(s, ti.f32), p, q])

    run()
    actual = values.to_numpy()
    expected = np.pad(np.arange(107) - 48, (0, 21)).reshape(-1, 32).sum(axis=1)
    np.testing.assert_array_equal(actual[:, 0], np.repeat(expected, 32))
    np.testing.assert_array_equal(actual[:, 1], np.repeat(expected * 0.25, 32))
    np.testing.assert_array_equal(actual[::32, 2], expected * 0.25)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_hierarchical_sum():
    # Directly exercise both production graph stages without a recipe search.
    from taichi_forge.graph._operators._reduction import _generated_reduction_kernels

    for dtype, host in [(ti.i32, np.int32), (ti.f32, np.float32)]:
        partial, finish = _generated_reduction_kernels(dtype, 128, 4)
        x = (np.arange(1249) % 37 - 15).astype(host)
        values = ti.ndarray(dtype, shape=len(x))
        values.from_numpy(x)
        scratch = ti.ndarray(dtype, shape=3)
        output = ti.ndarray(dtype, shape=1)
        partial(values, scratch, len(x), 128 * 3)
        finish(scratch, output, 3)
        np.testing.assert_array_equal(output.to_numpy(), [x.sum()])
