import os

import pytest
import numpy as np

import taichi_forge as ti
from taichi_forge.algorithms._operations import _differentiable
from taichi_forge.algorithms._planning import _providers
import taichi_forge.algorithms._algorithms as algorithms
import taichi_forge.algorithms._autodiff as _autodiff
from taichi_forge.lang import impl
from tests import test_utils


def _require_cuda_capability(name, description):
    prog = impl.get_runtime().prog
    available = hasattr(prog, name) and getattr(prog, name)()
    if available:
        return
    message = f"CUDA {description} is unavailable. Native Tape coverage requires " "the corresponding runtime provider."
    if os.environ.get("TI_REQUIRE_CUDA_NATIVE_AD_CAPABILITIES") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _native_copy_method_for_arch():
    arch = impl.current_cfg().arch
    if arch == ti.cuda:
        # Forward device copy kernels are available without the CUDA Toolkit,
        # but their Tape records still need native add/merge accumulation.
        # Treat the forward/backward pair as one capability contract.
        _require_cuda_capability(
            "cuda_device_add_merge_available", "native AD accumulation"
        )
        return "cuda_device"
    if arch == ti.vulkan:
        return "vulkan_native"
    return "cpu_native"


def _native_reduce_method_for_arch():
    arch = impl.current_cfg().arch
    if arch == ti.cuda:
        _require_cuda_capability("cuda_device_reduce_available", "native reduce")
        return "cuda_device"
    if arch == ti.vulkan:
        prog = impl.get_runtime().prog
        if not (hasattr(prog, "vulkan_reduce_available") and prog.vulkan_reduce_available()):
            pytest.skip("Vulkan native reduce is unavailable.")
        return "vulkan_native"
    return "cpu_native"


def _require_native_scatter_add_for_arch():
    arch = impl.current_cfg().arch
    prog = impl.get_runtime().prog
    if arch == ti.cuda:
        _require_cuda_capability(
            "cuda_device_scatter_add_available", "native scatter-add"
        )
        _require_cuda_capability(
            "cuda_device_add_merge_available", "native AD accumulation"
        )
    elif arch == ti.vulkan:
        if not (
            hasattr(prog, "vulkan_scatter_add_available")
            and prog.vulkan_scatter_add_available()
        ):
            pytest.skip("Vulkan native scatter-add is unavailable.")
        if not prog.vulkan_scatter_add_value_type_available(1):
            pytest.skip("Vulkan f32 scatter-add atomics are unavailable.")


def _require_native_grouped_reduce_for_arch():
    arch = impl.current_cfg().arch
    prog = impl.get_runtime().prog
    if arch == ti.cuda:
        _require_cuda_capability(
            "cuda_device_grouped_reduce_available", "native grouped-reduce"
        )
    elif arch == ti.vulkan:
        if not (
            hasattr(prog, "vulkan_grouped_reduce_available")
            and prog.vulkan_grouped_reduce_available()
        ):
            pytest.skip("Vulkan native grouped-reduce is unavailable.")
        if not prog.vulkan_grouped_reduce_atomic_value_type_available(1):
            pytest.skip("Vulkan f32 grouped-reduce atomics are unavailable.")


def _require_native_scan_for_arch():
    if impl.current_cfg().arch == ti.cuda:
        _require_cuda_capability("cuda_device_scan_available", "native scan")


def test_native_autodiff_no_tape_keeps_method(monkeypatch):
    monkeypatch.setattr(_autodiff, "is_tape_active", lambda: False)

    assert _autodiff.native_autodiff_method("transform", "auto") == "auto"
    assert (
        _autodiff.native_autodiff_method("transform", "vulkan_native")
        == "vulkan_native"
    )


def test_native_autodiff_auto_uses_kernel_fallback_under_tape(monkeypatch):
    monkeypatch.setattr(_autodiff, "is_tape_active", lambda: True)

    assert _autodiff.native_autodiff_method("transform", "auto") == "kernel"
    assert _autodiff.native_autodiff_method("gather", "auto") == "kernel"
    assert _autodiff.native_autodiff_method("scatter", "auto") == "kernel"
    assert _autodiff.native_autodiff_method("scan", "auto") == "kernel"
    assert _autodiff.native_autodiff_method("scatter_add", "auto") == "kernel"
    assert (
        _autodiff.native_autodiff_method("grouped_reduce", "auto", op="sum")
        == "kernel"
    )
    assert (
        _autodiff.native_autodiff_method("reduce", "auto", op="sum")
        == "field_atomic"
    )


def test_native_autodiff_explicit_native_rejected_under_tape(monkeypatch):
    monkeypatch.setattr(_autodiff, "is_tape_active", lambda: True)

    with pytest.raises(RuntimeError, match="method='cuda_device'.*ti.ad.Tape"):
        _autodiff.native_autodiff_method("transform", "cuda_device")
    with pytest.raises(RuntimeError, match="method='vulkan_native'.*ti.ad.Tape"):
        _autodiff.native_autodiff_method("gather", "vulkan_native")
    with pytest.raises(RuntimeError, match="method='cpu_native'.*ti.ad.Tape"):
        _autodiff.native_autodiff_method("scatter", "cpu_native")
    with pytest.raises(RuntimeError, match="method='cuda_cub'.*ti.ad.Tape"):
        _autodiff.native_autodiff_method("scan", "cuda_cub")
    with pytest.raises(RuntimeError, match="method='cuda_two_level'.*ti.ad.Tape"):
        _autodiff.native_autodiff_method("scatter_add", "cuda_two_level")


def test_native_autodiff_rejects_non_differentiable_native_reduce_op(monkeypatch):
    monkeypatch.setattr(_autodiff, "is_tape_active", lambda: True)

    with pytest.raises(RuntimeError, match="op='max'.*no native autodiff policy"):
        _autodiff.native_autodiff_method("reduce", "auto", op="max")
    assert (
        _autodiff.native_autodiff_method("reduce", "field_atomic", op="max")
        == "field_atomic"
    )


def test_native_ad_record_and_bridge_insert(monkeypatch):
    calls = []

    class FakeTape:
        def __init__(self):
            self.records = []

        def insert_native(self, record):
            self.records.append(record)

    def backward(a, *, scale):
        calls.append(a * scale)

    tape = FakeTape()
    bridge = _autodiff.NativePrimitiveADBridge()
    bridge.register_backward("transform", "cuda_device", backward)
    monkeypatch.setattr(_autodiff, "active_tape", lambda: tape)

    assert bridge.record("transform", "cuda_device", 3, scale=2)
    assert len(tape.records) == 1
    tape.records[0].grad()
    assert calls == [6]


def test_native_ad_record_suppresses_nested_tape_routing(monkeypatch):
    states = []

    class FakeTape:
        def __init__(self):
            self.records = []

        def insert_native(self, record):
            self.records.append(record)

    def backward():
        states.append(_autodiff.is_tape_active())

    tape = FakeTape()
    monkeypatch.setattr(_autodiff, "active_tape", lambda: tape)
    assert _autodiff.is_tape_active()
    assert _autodiff.native_primitive_ad.record_callable(
        "transform", "cpu_native", backward
    )
    tape.records[0].grad()
    assert states == [False]
    assert _autodiff.is_tape_active()


@pytest.mark.parametrize("stop", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_custom_scope_owns_native_gather(stop):
    _require_native_scatter_add_for_arch()
    src = ti.ndarray(ti.f32, 1, needs_grad=True)
    dst = ti.ndarray(ti.f32, 1, needs_grad=True)
    index = ti.ndarray(ti.i32, 1)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.fill(7)
    method = _native_copy_method_for_arch()

    @ti.kernel
    def observe(v: ti.types.ndarray(ti.f32, ndim=1)):
        loss[None] = 3 * v[0]

    def gather():
        ti.algorithms.experimental_gather(src, index, dst, method=method)

    outer = (ti.ad.no_grad if stop else ti.ad.grad_replaced)(gather)
    if not stop:

        @ti.ad.grad_for(outer)
        def backward():
            src.grad[0] += dst.grad[0]

    with ti.ad.Tape(loss) as tape:
        outer()
        observe(dst)
        assert len(tape.calls) == 2
    assert loss[None] == 21
    assert src.grad[0] == (0 if stop else 3)


@pytest.mark.parametrize("field_storage", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_gather_replays_each_calls_indices(field_storage):
    _require_native_scatter_add_for_arch()
    storage = ti.field if field_storage else ti.ndarray
    x, a, b = [storage(ti.f32, shape=3, needs_grad=True) for _ in range(3)]
    index = storage(ti.i32, shape=3)
    first = np.array([0, 0, 2], dtype=np.int32)
    second = np.array([1, 1, 0], dtype=np.int32)
    x.from_numpy(np.array([2, 3, 5], dtype=np.float32))
    method = _native_copy_method_for_arch()
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    port = ti.template() if field_storage else ti.types.ndarray(ti.f32, ndim=1)

    @ti.kernel
    def observe(a: port, b: port):
        for i in range(3):
            loss[None] += a[i] + 2 * b[i]

    index.from_numpy(first)
    with ti.ad.Tape(loss):
        ti.algorithms.experimental_gather(x, index, a, method=method)
        index.from_numpy(second)
        ti.algorithms.experimental_gather(x, index, b, method=method)
        observe(a, b)
        index.fill(2)
    assert loss[None] == 25
    np.testing.assert_array_equal(x.grad.to_numpy(), [4, 4, 1])


@pytest.mark.parametrize("field_storage", [False, True])
@pytest.mark.parametrize("method", ["auto", "kernel"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_indexed_tape_preserves_forward_map(field_storage, method):
    storage = ti.field if field_storage else ti.ndarray
    x, y = [storage(ti.f32, shape=3, needs_grad=True) for _ in range(2)]
    indices = storage(ti.i32, shape=3)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    port = ti.template() if field_storage else ti.types.ndarray(ti.f32, ndim=1)
    x.from_numpy(np.array([2, 4, 8], dtype=np.float32))

    @ti.kernel
    def observe(y: port):
        loss[None] = y[0] + 3 * y[1] + 7 * y[2]

    for op, ids, expected_y, expected_grad in (
        (algorithms.experimental_gather, [1, 2, 0], [4, 8, 2], [7, 1, 3]),
        (algorithms.experimental_scatter, [1, 2, 0], [8, 2, 4], [3, 7, 1]),
        (algorithms.experimental_scatter_add, [1, 2, 0], [8, 2, 4], [3, 7, 1]),
        (algorithms.experimental_scatter_add, [1, 1, 0], [8, 6, 0], [3, 3, 1]),
    ):
        indices.from_numpy(np.array(ids, dtype=np.int32))
        y.fill(0)
        with ti.ad.Tape(loss):
            op(x, indices, y, method=method)
            observe(y)
            indices.from_numpy(np.array([2, 0, 1], dtype=np.int32))
        np.testing.assert_array_equal(y.to_numpy(), expected_y)
        np.testing.assert_array_equal(x.grad.to_numpy(), expected_grad, err_msg=op.__name__)

    # Reusing the same destination is valid for accumulation. Refill on
    # device, including after the last call, and measure only warm Tape work.
    stats = impl.get_runtime().prog._runtime_statistics_snapshot
    for warm in (False, True):
        indices.from_numpy(np.array([1, 2, 0], dtype=np.int32))
        y.fill(0)
        before = stats()
        with ti.ad.Tape(loss):
            algorithms.experimental_scatter_add(x, indices, y, method=method)
            indices.fill(1)
            algorithms.experimental_scatter_add(x, indices, y, method=method)
            indices.fill(2)
            observe(y)
        after = stats()
        if warm:
            assert after["synchronization"]["program_syncs"] == before["synchronization"]["program_syncs"]
            for key in ("host_to_device_bytes", "device_to_host_bytes"):
                assert after["transfer"][key] == before["transfer"][key]
        np.testing.assert_array_equal(y.to_numpy(), [8, 16, 4])
        np.testing.assert_array_equal(x.grad.to_numpy(), [6, 10, 4])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_indexed_helper_tape_strided_offset_indices():
    x = ti.field(ti.f32, shape=3, needs_grad=True)
    y = ti.field(ti.f32, shape=3, needs_grad=True)
    indices, neighbor = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, 3).place(indices, neighbor, offset=5)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.array([2, 4, 8], dtype=np.float32))
    indices.from_numpy(np.array([1, 2, 0], dtype=np.int32))
    neighbor.fill(2)

    @ti.kernel
    def observe():
        loss[None] = y[0] + 3 * y[1] + 7 * y[2]

    with ti.ad.Tape(loss):
        algorithms.experimental_scatter_add(x, indices, y, method="kernel")
        observe()
        indices.fill(2)
    np.testing.assert_array_equal(y.to_numpy(), [8, 2, 4])
    np.testing.assert_array_equal(x.grad.to_numpy(), [3, 7, 1])


@pytest.mark.parametrize("field_storage", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_gather_vulkan_backward_without_native_f32_scatter_add(monkeypatch, field_storage):
    value_available = algorithms._prog_value_available
    scatter_add_kernel = algorithms._scatter_add_kernel
    calls = []

    def available(prog, name, *args, **kwargs):
        if name == "vulkan_scatter_add_value_type_available" and args == (1,):
            return False
        return value_available(prog, name, *args, **kwargs)

    def fallback(src, indices, dst):
        calls.append(src.dtype)
        return scatter_add_kernel(src, indices, dst)

    monkeypatch.setattr(_providers, "_prog_value_available", available)
    monkeypatch.setattr(_differentiable, "_scatter_add_kernel", fallback)
    storage = ti.field if field_storage else ti.ndarray
    x, y = [storage(ti.f32, shape=3, needs_grad=True) for _ in range(2)]
    indices = storage(ti.i32, shape=3)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    port = ti.template() if field_storage else ti.types.ndarray(ti.f32, ndim=1)
    x.from_numpy(np.array([2, 4, 8], dtype=np.float32))

    @ti.kernel
    def observe(y: port):
        loss[None] = y[0] + 3 * y[1] + 7 * y[2]

    stats = impl.get_runtime().prog._runtime_statistics_snapshot
    for ids, expected_y, expected_loss, expected_grad in (
        ([1, 2, 0], [4, 8, 2], 42, [7, 1, 3]),
        ([1, 1, 0], [4, 4, 2], 30, [7, 4, 0]),
    ):
        indices.from_numpy(np.array(ids, dtype=np.int32))
        before = stats()
        with ti.ad.Tape(loss) as tape:
            algorithms.experimental_gather(x, indices, y)
            assert tape.calls[0][0].backend == "vulkan_native"
            observe(y)
        after = stats()
        if len(calls) == 2:
            assert after["synchronization"]["program_syncs"] == before["synchronization"]["program_syncs"]
            for key in ("host_to_device_bytes", "device_to_host_bytes"):
                assert after["transfer"][key] == before["transfer"][key]
        np.testing.assert_array_equal(y.to_numpy(), expected_y)
        assert loss[None] == expected_loss
        np.testing.assert_array_equal(x.grad.to_numpy(), expected_grad)
    assert calls == [ti.f32, ti.f32]
    y.fill(0)
    with ti.ad.Tape(loss):
        algorithms.experimental_scatter_add(x, indices, y)
        observe(y)
        indices.fill(2)
    assert calls == [ti.f32] * 3
    np.testing.assert_array_equal(y.to_numpy(), [8, 6, 0])
    np.testing.assert_array_equal(x.grad.to_numpy(), [3, 3, 1])
    with pytest.raises(RuntimeError, match="available native"):
        algorithms.experimental_scatter_add(x, indices, y, method="vulkan_native")


@pytest.mark.parametrize("field_component", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_transform_overwrite_and_inplace_cotangents(field_component):
    if field_component:
        x, z = [ti.field(ti.f32, shape=8, needs_grad=True) for _ in range(2)]
        owner = ti.Vector.field(1, ti.f32, shape=8, needs_grad=True)
        y, alias = owner.get_scalar_field(0), owner.get_scalar_field(0)
    else:
        x, z, y = [ti.ndarray(ti.f32, 8, needs_grad=True) for _ in range(3)]
        alias = y
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    method = _native_copy_method_for_arch()
    x.fill(2)
    z.fill(5)

    port = ti.template() if field_component else ti.types.ndarray(ti.f32, ndim=1)

    @ti.kernel
    def observe(v: port, weight: ti.f32):
        for i in v:
            loss[None] += weight * v[i]

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_transform(x, y, scale=2, method=method)
        observe(y, 1)
        ti.algorithms.experimental_transform(z, y, scale=3, method=method)
        ti.algorithms.experimental_transform(y, alias, scale=2, method=method)
        observe(y, 1)
        observe(y, 3)
    assert loss[None] == 8 * (4 + 4 * 30)
    np.testing.assert_array_equal(x.grad.to_numpy(), 2)
    np.testing.assert_array_equal(z.grad.to_numpy(), 24)
    np.testing.assert_array_equal(y.grad.to_numpy(), 0)


@test_utils.test(arch=[ti.cpu])
def test_transform_auto_preserves_tape_gradients():
    x = ti.field(ti.f32, shape=4, needs_grad=True)
    y = ti.field(ti.f32, shape=4, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def init():
        for i in x:
            x[i] = i + 1

    @ti.kernel
    def sum_y():
        for i in y:
            loss[None] += y[i]

    init()
    with ti.ad.Tape(loss):
        ti.algorithms.experimental_transform(
            x, y, scale=3.0, bias=1.0, method="auto"
        )
        sum_y()

    assert loss[None] == pytest.approx(34.0)
    for i in range(4):
        assert x.grad[i] == pytest.approx(3.0)


@test_utils.test(
    arch=[ti.cpu, ti.cuda, ti.vulkan],
    exclude=[(ti.vulkan, "Darwin")],
    offline_cache=False,
)
def test_transform_cpu_native_tape_gradients_ndarray():
    n = 8
    x = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    y = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.arange(n, dtype=np.float32))

    @ti.kernel
    def sum_y(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(n):
            loss[None] += arr[i]

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_transform(
            x, y, scale=2.5, bias=1.0, method=_native_copy_method_for_arch()
        )
        sum_y(y)

    grads = x.grad.to_numpy()
    for i in range(n):
        assert grads[i] == pytest.approx(2.5)


@test_utils.test(
    arch=[ti.cpu, ti.cuda, ti.vulkan],
    exclude=[(ti.vulkan, "Darwin")],
    offline_cache=False,
)
def test_gather_cpu_native_tape_gradients_ndarray():
    _require_native_scatter_add_for_arch()

    src = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))

    @ti.kernel
    def sum_dst(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(6):
            loss[None] += arr[i]

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_gather(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        sum_dst(dst)

    np.testing.assert_allclose(
        src.grad.to_numpy(), np.array([1, 2, 2, 0, 1], dtype=np.float32)
    )


@test_utils.test(
    arch=[ti.cpu, ti.cuda, ti.vulkan],
    exclude=[(ti.vulkan, "Darwin")],
    offline_cache=False,
)
def test_scatter_add_cpu_native_tape_gradients_ndarray():
    _require_native_scatter_add_for_arch()

    src = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.ones(6, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))
    dst.fill(0)

    @ti.kernel
    def sum_dst(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(5):
            loss[None] += arr[i]

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter_add(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        sum_dst(dst)

    np.testing.assert_allclose(src.grad.to_numpy(), np.ones(6, dtype=np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_cpu_native_tape_gradients_ndarray():
    src = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=5)
    dst = ti.ndarray(ti.f32, shape=7, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([2, 5, 1, 6, 3], dtype=np.int32))
    dst.fill(0)

    @ti.kernel
    def weighted_sum(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        loss[None] += arr[1] * 2.0
        loss[None] += arr[2] * 3.0
        loss[None] += arr[3] * 5.0
        loss[None] += arr[5] * 7.0
        loss[None] += arr[6] * 11.0

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        weighted_sum(dst)

    np.testing.assert_allclose(
        src.grad.to_numpy(), np.array([3, 7, 2, 11, 5], dtype=np.float32)
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scan_native_tape_gradients_ndarray():
    _require_native_scan_for_arch()
    n = 7
    values = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    values.from_numpy(np.arange(1, n + 1, dtype=np.float32))
    scanner = ti.algorithms.PrefixSumExecutor(n)

    @ti.kernel
    def sum_values(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(n):
            loss[None] += arr[i]

    with ti.ad.Tape(loss):
        scanner.run(values)
        sum_values(values)

    np.testing.assert_allclose(
        values.grad.to_numpy(),
        np.arange(n, 0, -1, dtype=np.float32),
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_reduce_cpu_native_tape_gradients_ndarray():
    values = ti.ndarray(ti.f32, shape=7, needs_grad=True)
    output = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    values.from_numpy(np.arange(7, dtype=np.float32))

    with ti.ad.Tape(output):
        ti.algorithms.experimental_reduce(
            values, output, op="sum", method=_native_reduce_method_for_arch()
        )

    np.testing.assert_allclose(values.grad.to_numpy(), np.ones(7, dtype=np.float32))


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_transform_vulkan_native_tape_gradients_ndarray_chain():
    n = 8
    x = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    y = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    x.from_numpy(np.arange(n, dtype=np.float32))

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_transform(
            x, y, scale=2.5, bias=1.0, method="vulkan_native"
        )
        ti.algorithms.experimental_reduce(y, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(x.grad.to_numpy(), np.full(n, 2.5, dtype=np.float32))


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_gather_vulkan_native_tape_gradients_ndarray_chain():
    _require_native_scatter_add_for_arch()

    src = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_gather(src, indices, dst, method="vulkan_native")
        ti.algorithms.experimental_reduce(dst, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(
        src.grad.to_numpy(), np.array([1, 2, 2, 0, 1], dtype=np.float32)
    )


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_add_vulkan_native_tape_gradients_ndarray_chain():
    _require_native_scatter_add_for_arch()

    src = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    src.from_numpy(np.ones(6, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))
    dst.fill(0)

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter_add(
            src, indices, dst, method="vulkan_native"
        )
        ti.algorithms.experimental_reduce(dst, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(src.grad.to_numpy(), np.ones(6, dtype=np.float32))


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_vulkan_native_tape_gradients_ndarray_chain():
    src = ti.ndarray(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=5)
    dst = ti.ndarray(ti.f32, shape=7, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([2, 5, 1, 6, 3], dtype=np.int32))
    dst.fill(0)

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter(src, indices, dst, method="vulkan_native")
        ti.algorithms.experimental_reduce(dst, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(src.grad.to_numpy(), np.ones(5, dtype=np.float32))


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scan_vulkan_native_tape_gradients_ndarray_chain():
    n = 7
    values = ti.ndarray(ti.f32, shape=n, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    values.from_numpy(np.arange(1, n + 1, dtype=np.float32))
    scanner = ti.algorithms.PrefixSumExecutor(n)

    with ti.ad.Tape(loss):
        scanner.run(values)
        ti.algorithms.experimental_reduce(values, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(
        values.grad.to_numpy(), np.arange(n, 0, -1, dtype=np.float32)
    )


@test_utils.test(arch=[ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_grouped_reduce_vulkan_native_tape_gradients_ndarray_chain():
    _require_native_grouped_reduce_for_arch()

    keys = ti.ndarray(ti.i32, shape=6)
    values = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    output = ti.ndarray(ti.f32, shape=3, needs_grad=True)
    loss = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    keys.from_numpy(np.array([0, 1, 2, 2, 1, 0], dtype=np.int32))
    values.from_numpy(np.ones(6, dtype=np.float32))

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_grouped_reduce(
            keys, values, output, op="sum", method="vulkan_native"
        )
        ti.algorithms.experimental_reduce(output, loss, op="sum", method="vulkan_native")

    np.testing.assert_allclose(values.grad.to_numpy(), np.ones(6, dtype=np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_reduce_native_tape_gradients_dense_field():
    n = 9
    values = ti.field(ti.f32, shape=n, needs_grad=True)
    output = ti.field(ti.f32, shape=(), needs_grad=True)
    values.from_numpy(np.arange(n, dtype=np.float32))

    with ti.ad.Tape(output):
        ti.algorithms.experimental_reduce(
            values, output, op="sum", method=_native_reduce_method_for_arch()
        )

    actual = np.array([values.grad[i] for i in range(n)], dtype=np.float32)
    np.testing.assert_allclose(actual, np.ones(n, dtype=np.float32))


@test_utils.test(
    arch=[ti.cpu, ti.cuda, ti.vulkan],
    exclude=[(ti.vulkan, "Darwin")],
    offline_cache=False,
)
def test_grouped_reduce_cpu_native_tape_gradients_ndarray():
    _require_native_grouped_reduce_for_arch()

    keys = ti.ndarray(ti.i32, shape=6)
    values = ti.ndarray(ti.f32, shape=6, needs_grad=True)
    output = ti.ndarray(ti.f32, shape=3, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    keys.from_numpy(np.array([0, 1, 2, 2, 1, 0], dtype=np.int32))
    values.from_numpy(np.ones(6, dtype=np.float32))

    @ti.kernel
    def weighted_sum(arr: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        loss[None] += arr[0] * 2.0
        loss[None] += arr[1] * 3.0
        loss[None] += arr[2] * 5.0

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_grouped_reduce(
            keys, values, output, op="sum", method=_native_copy_method_for_arch()
        )
        weighted_sum(output)

    np.testing.assert_allclose(
        values.grad.to_numpy(), np.array([2, 3, 5, 5, 3, 2], dtype=np.float32)
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_transform_native_tape_gradients_dense_field():
    n = 8
    x = ti.field(ti.f32, shape=n, needs_grad=True)
    y = ti.field(ti.f32, shape=n, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.arange(n, dtype=np.float32))

    @ti.kernel
    def sum_y():
        for i in y:
            loss[None] += y[i]

    # Grad fields can be packed at offsets that are not Vulkan descriptor
    # boundaries. Exercise both real backward accumulation and cached replay;
    # SyncVal must also accept these bindings, not just the numerical result.
    for scale in (2.5, -3.0):
        with ti.ad.Tape(loss):
            ti.algorithms.experimental_transform(
                x, y, scale=scale, bias=1.0, method=_native_copy_method_for_arch()
            )
            sum_y()
        actual = np.array([x.grad[i] for i in range(n)], dtype=np.float32)
        np.testing.assert_allclose(actual, np.full(n, scale, dtype=np.float32))
        np.testing.assert_array_equal(y.to_numpy(), np.arange(n, dtype=np.float32) * scale + 1)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_transform_native_tape_gradients_dense_matrix_field():
    n = 8
    x = ti.Vector.field(2, ti.f32, shape=n, needs_grad=True)
    y = ti.Vector.field(2, ti.f32, shape=n, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x.from_numpy(np.arange(n * 2, dtype=np.float32).reshape(n, 2))

    @ti.kernel
    def weighted_sum():
        for i in y:
            loss[None] += y[i][0] * 2.0 + y[i][1] * 3.0

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_transform(
            x, y, scale=2.5, bias=1.0, method=_native_copy_method_for_arch()
        )
        weighted_sum()

    expected = np.tile(np.array([5.0, 7.5], dtype=np.float32), (n, 1))
    np.testing.assert_allclose(x.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_gather_native_tape_gradients_dense_field():
    _require_native_scatter_add_for_arch()

    src = ti.field(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.field(ti.f32, shape=6, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))

    @ti.kernel
    def sum_dst():
        for i in dst:
            loss[None] += dst[i]

    # The native source/destination and their gradients can occupy unaligned
    # slices of the same root. Validate real Tape replay as indices change.
    for index_data in (
        np.array([0, 1, 2, 2, 4, 1], dtype=np.int32),
        np.array([4, 0, 0, 3, 3, 2], dtype=np.int32),
    ):
        indices.from_numpy(index_data)
        with ti.ad.Tape(loss):
            ti.algorithms.experimental_gather(
                src, indices, dst, method=_native_copy_method_for_arch()
            )
            sum_dst()
        np.testing.assert_array_equal(
            dst.to_numpy(), np.arange(5, dtype=np.float32)[index_data]
        )
        np.testing.assert_allclose(
            src.grad.to_numpy(), np.bincount(index_data, minlength=5)
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_gather_native_tape_gradients_dense_matrix_field():
    _require_native_scatter_add_for_arch()

    src = ti.Vector.field(2, ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.Vector.field(2, ti.f32, shape=6, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(10, dtype=np.float32).reshape(5, 2))
    index_data = np.array([0, 1, 2, 2, 4, 1], dtype=np.int32)
    indices.from_numpy(index_data)

    @ti.kernel
    def weighted_sum():
        for i in dst:
            loss[None] += dst[i][0] * ti.cast(i + 1, ti.f32)
            loss[None] += dst[i][1] * ti.cast(i + 2, ti.f32)

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_gather(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        weighted_sum()

    expected = np.zeros((5, 2), dtype=np.float32)
    for i, target in enumerate(index_data):
        expected[target, 0] += i + 1
        expected[target, 1] += i + 2
    np.testing.assert_allclose(src.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_add_native_tape_gradients_dense_field():
    _require_native_scatter_add_for_arch()

    src = ti.field(ti.f32, shape=6, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.field(ti.f32, shape=5, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.ones(6, dtype=np.float32))
    indices.from_numpy(np.array([0, 1, 2, 2, 4, 1], dtype=np.int32))
    dst.fill(0)

    @ti.kernel
    def sum_dst():
        for i in dst:
            loss[None] += dst[i]

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter_add(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        sum_dst()

    actual = np.array([src.grad[i] for i in range(6)], dtype=np.float32)
    np.testing.assert_allclose(actual, np.ones(6, dtype=np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_add_native_tape_gradients_dense_matrix_field():
    _require_native_scatter_add_for_arch()

    src = ti.Vector.field(2, ti.f32, shape=6, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=6)
    dst = ti.Vector.field(2, ti.f32, shape=5, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.ones((6, 2), dtype=np.float32))
    index_data = np.array([0, 1, 2, 2, 4, 1], dtype=np.int32)
    indices.from_numpy(index_data)
    dst.fill(0)

    @ti.kernel
    def weighted_sum():
        for i in dst:
            loss[None] += dst[i][0] * ti.cast(i + 1, ti.f32)
            loss[None] += dst[i][1] * ti.cast(i + 2, ti.f32)

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter_add(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        weighted_sum()

    expected = np.zeros((6, 2), dtype=np.float32)
    for i, target in enumerate(index_data):
        expected[i, 0] = target + 1
        expected[i, 1] = target + 2
    np.testing.assert_allclose(src.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_native_tape_gradients_dense_field():
    src = ti.field(ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=5)
    dst = ti.field(ti.f32, shape=7, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(5, dtype=np.float32))
    indices.from_numpy(np.array([2, 5, 1, 6, 3], dtype=np.int32))
    dst.fill(0)

    @ti.kernel
    def weighted_sum():
        loss[None] += dst[1] * 2.0
        loss[None] += dst[2] * 3.0
        loss[None] += dst[3] * 5.0
        loss[None] += dst[5] * 7.0
        loss[None] += dst[6] * 11.0

    weights = np.array([0, 2, 3, 5, 0, 7, 11], dtype=np.float32)
    for index_data in (
        np.array([2, 5, 1, 6, 3], dtype=np.int32),
        np.array([0, 6, 2, 4, 5], dtype=np.int32),
    ):
        indices.from_numpy(index_data)
        dst.fill(0)
        with ti.ad.Tape(loss):
            ti.algorithms.experimental_scatter(
                src, indices, dst, method=_native_copy_method_for_arch()
            )
            weighted_sum()
        expected = np.zeros(7, dtype=np.float32)
        expected[index_data] = np.arange(5, dtype=np.float32)
        np.testing.assert_array_equal(dst.to_numpy(), expected)
        np.testing.assert_allclose(src.grad.to_numpy(), weights[index_data])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scatter_native_tape_gradients_dense_matrix_field():
    src = ti.Vector.field(2, ti.f32, shape=5, needs_grad=True)
    indices = ti.ndarray(ti.i32, shape=5)
    dst = ti.Vector.field(2, ti.f32, shape=7, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    src.from_numpy(np.arange(10, dtype=np.float32).reshape(5, 2))
    index_data = np.array([2, 5, 1, 6, 3], dtype=np.int32)
    indices.from_numpy(index_data)
    dst.fill(0)

    @ti.kernel
    def weighted_sum():
        for i in dst:
            loss[None] += dst[i][0] * ti.cast(i + 1, ti.f32)
            loss[None] += dst[i][1] * ti.cast(i + 2, ti.f32)

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_scatter(
            src, indices, dst, method=_native_copy_method_for_arch()
        )
        weighted_sum()

    expected = np.zeros((5, 2), dtype=np.float32)
    for i, target in enumerate(index_data):
        expected[i, 0] = target + 1
        expected[i, 1] = target + 2
    np.testing.assert_allclose(src.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scan_native_tape_gradients_dense_field():
    _require_native_scan_for_arch()
    n = 7
    values = ti.field(ti.f32, shape=n, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    values.from_numpy(np.arange(1, n + 1, dtype=np.float32))
    scanner = ti.algorithms.PrefixSumExecutor(n)

    @ti.kernel
    def sum_values():
        for i in values:
            loss[None] += values[i]

    with ti.ad.Tape(loss):
        scanner.run(values)
        sum_values()

    actual = np.array([values.grad[i] for i in range(n)], dtype=np.float32)
    np.testing.assert_allclose(actual, np.arange(n, 0, -1, dtype=np.float32))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_scan_native_tape_gradients_dense_matrix_field():
    _require_native_scan_for_arch()
    n = 7
    values = ti.Vector.field(2, ti.f32, shape=n, needs_grad=True)
    weight_field = ti.Vector.field(2, ti.f32, shape=n)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    initial = np.arange(1, n * 2 + 1, dtype=np.float32).reshape(n, 2)
    weights = np.stack(
        (
            np.arange(1, n + 1, dtype=np.float32),
            np.arange(2, n + 2, dtype=np.float32),
        ),
        axis=1,
    )
    values.from_numpy(initial)
    weight_field.from_numpy(weights)
    scanner = ti.algorithms.PrefixSumExecutor(n)

    @ti.kernel
    def weighted_sum():
        for i in values:
            loss[None] += values[i][0] * weight_field[i][0]
            loss[None] += values[i][1] * weight_field[i][1]

    with ti.ad.Tape(loss):
        scanner.run(values)
        weighted_sum()

    expected = np.flip(np.cumsum(np.flip(weights, axis=0), axis=0), axis=0)
    np.testing.assert_allclose(values.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_grouped_reduce_native_tape_gradients_dense_field():
    _require_native_grouped_reduce_for_arch()

    keys = ti.field(ti.i32, shape=6)
    values = ti.field(ti.f32, shape=6, needs_grad=True)
    output = ti.field(ti.f32, shape=3, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    keys.from_numpy(np.array([0, 1, 2, 2, 1, 0], dtype=np.int32))
    values.from_numpy(np.ones(6, dtype=np.float32))

    @ti.kernel
    def weighted_sum():
        loss[None] += output[0] * 2.0
        loss[None] += output[1] * 3.0
        loss[None] += output[2] * 5.0

    with ti.ad.Tape(loss):
        ti.algorithms.experimental_grouped_reduce(
            keys, values, output, op="sum", method=_native_copy_method_for_arch()
        )
        weighted_sum()

    actual = np.array([values.grad[i] for i in range(6)], dtype=np.float32)
    np.testing.assert_allclose(
        actual, np.array([2, 3, 5, 5, 3, 2], dtype=np.float32)
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")])
def test_grouped_reduce_native_tape_gradients_dense_matrix_field():
    _require_native_grouped_reduce_for_arch()

    key_data = np.array([0, 1, 2, 2, 1, 0], dtype=np.int32)
    expected = np.zeros((6, 2), dtype=np.float32)
    for i, key in enumerate(key_data):
        expected[i, 0] = key + 2
        expected[i, 1] = key + 5

    for keys_as_field in (False, True):
        keys = ti.field(ti.i32, shape=6) if keys_as_field else ti.ndarray(ti.i32, shape=6)
        values = ti.Vector.field(2, ti.f32, shape=6, needs_grad=True)
        output = ti.Vector.field(2, ti.f32, shape=3, needs_grad=True)
        loss = ti.field(ti.f32, shape=(), needs_grad=True)
        keys.from_numpy(key_data)
        values.from_numpy(np.ones((6, 2), dtype=np.float32))

        @ti.kernel
        def weighted_sum():
            for i in output:
                loss[None] += output[i][0] * ti.cast(i + 2, ti.f32)
                loss[None] += output[i][1] * ti.cast(i + 5, ti.f32)

        with ti.ad.Tape(loss):
            ti.algorithms.experimental_grouped_reduce(
                keys, values, output, op="sum", method=_native_copy_method_for_arch()
            )
            weighted_sum()

        np.testing.assert_allclose(values.grad.to_numpy(), expected)
