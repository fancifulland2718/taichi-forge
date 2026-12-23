"""Late readers installed by Torch operations inside a submitted batch."""

from contextlib import nullcontext

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _after_first(torch, operation, observe):
    class Observe(torch.overrides.TorchFunctionMode):
        fired = False

        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func is operation and not self.fired:
                self.fired = True
                observe()
            return result

    return Observe()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("pack", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_new_save_between_clear_or_pack_and_kernel_keeps_gradient(native, pack):
    torch = _torch()

    @ti.kernel
    def write(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i] + 2

    launch = ti.interop.launch_torch_batch
    dst = ti.ndarray(ti.f32, 32) if native else torch.empty(32, device="cuda")
    visible = ti.interop.torch_cuda_view(dst) if native else dst
    src = torch.full((64,), 5.0, device="cuda")
    launch([(write, (src[:32], dst))])
    visible.fill_(3)
    weight = torch.ones_like(visible, requires_grad=True)
    prefix = torch.ones_like(visible)
    source = src[::2] if pack else src[:32]
    read = ti.interop.defer_torch_cuda_read(source, allow_strided=pack)
    commands = [] if pack else [(ti.interop.torch_cuda_zero, (prefix,))]
    commands.append((write, (read, dst)))
    losses = []

    def save():
        losses.append((weight * visible).sum())

    hook = _after_first(torch, torch.Tensor.copy_ if pack else torch.Tensor.zero_, save)
    with ti.interop.torch_cuda_saved_group(protect=True) as group, hook:
        with pytest.raises(ti.interop.TorchCudaReservedWriteError, match="reserved"):
            launch(commands, pack_inputs=pack)
    assert group.saved_count == 1 and not group.snapshot_bytes
    assert read.closed and visible.eq(3).all()
    if not pack:
        assert not prefix.count_nonzero()
    with group.consume():
        (grad,) = torch.autograd.grad(losses[0], weight)
    assert grad.eq(3).all()
    copied = launch([(write, (source, dst))], pack_inputs=pack)
    assert copied == (source.nbytes if pack else None)
    assert visible.eq(7).all()


@pytest.mark.parametrize("pipeline", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_new_read_between_zero_targets_orders_partial_failure(pipeline):
    torch = _torch()

    caller = torch.cuda.Stream()
    other = torch.cuda.Stream()
    first = torch.full((32,), 3.0, device="cuda")
    second = torch.full_like(first, 5)
    loans = []

    def observe():
        torch.cuda._sleep(500000)
        loans.append(ti.interop.defer_torch_cuda_read(second))

    caller.wait_stream(torch.cuda.default_stream())
    scope = ti.interop.torch_cuda_pipeline() if pipeline else nullcontext()
    with torch.cuda.stream(caller), scope as pipe:
        launch = pipe.launch_batch if pipeline else ti.interop.launch_torch_batch
        with _after_first(torch, torch.Tensor.zero_, observe), pytest.raises(ti.interop.TorchCudaReservedWriteError, match="reserved"):
            launch([(ti.interop.torch_cuda_zero, (first, second))])
        if pipeline:
            with torch.cuda.stream(other), pipe.access(reads=(first, loans[0])) as (a, b):
                result = a + b
        else:
            with ti.interop.torch_cuda_access(first, loans[0]) as (a, b):
                result = a + b
        assert loans[0].closed
        launch([(ti.interop.torch_cuda_zero, (second,))])
    with torch.cuda.stream(other if pipeline else caller):
        assert result.eq(5).all()
    assert not first.count_nonzero() and not second.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_new_native_export_prevents_unversioned_clear():
    torch = _torch()
    first = torch.ones(16, device="cuda")
    second = ti.ndarray(ti.f32, 16)
    second.fill(9)
    views = []

    def export():
        views.append(ti.interop.torch_cuda_view(second))

    clear = ti.interop.torch_cuda_zero
    with _after_first(torch, torch.Tensor.zero_, export), pytest.raises(RuntimeError, match="exported"):
        ti.interop.launch_torch_batch([(clear, (first,)), (clear, (second,))])
    assert not first.count_nonzero() and views[0].eq(9).all()
    version = views[0]._version
    clear(second)
    assert views[0]._version > version and not views[0].count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_new_read_can_share_a_finished_write_and_a_later_reader():
    torch = _torch()

    @ti.kernel
    def read(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i] + 1

    x = torch.ones(32, device="cuda")
    y = torch.empty_like(x)
    loans = []

    def observe():
        loans.append(ti.interop.defer_torch_cuda_read(x))

    with _after_first(torch, torch.Tensor.zero_, observe):
        ti.interop.launch_torch_batch([(ti.interop.torch_cuda_zero, (x,)), (read, (x, y))])
    with ti.interop.torch_cuda_access(loans[0]) as (result,):
        assert not result.count_nonzero()
    assert y.eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prior_reservation_blocks_later_packing_before_copy(monkeypatch):
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1)):
        for i in dst:
            dst[i] = src[i]

    src = torch.arange(64, device="cuda", dtype=torch.int32)[::2]
    dst = torch.full_like(src, 5)
    prefix = torch.ones_like(dst)
    loans = []

    def observe():
        loans.append(ti.interop.defer_torch_cuda_read(dst))

    def unexpected(*args, **kwargs):
        pytest.fail("copied an input for an already blocked command")

    commands = [(ti.interop.torch_cuda_zero, (prefix,)), (copy, (src, dst))]
    with _after_first(torch, torch.Tensor.zero_, observe), monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", unexpected)
        with pytest.raises(ti.interop.TorchCudaReservedWriteError, match="reserved"):
            ti.interop.launch_torch_batch(commands, pack_inputs=True)
    assert not prefix.count_nonzero() and dst.eq(5).all()
    loans.pop().close()
    assert ti.interop.launch_torch_batch(commands, pack_inputs=True) == src.nbytes
    torch.testing.assert_close(dst, src)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_write_conflict_type_preserves_unrelated_callback_failure():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["batch_reentrant_reservations"]
    assert issubclass(ti.interop.TorchCudaReservedWriteError, RuntimeError)
    x = torch.ones(32, device="cuda")
    loan = ti.interop.defer_torch_cuda_read(x)
    with pytest.raises(ti.interop.TorchCudaReservedWriteError):
        ti.interop.torch_cuda_zero(x)
    loan.close()
    failure = RuntimeError("reserved by application")

    def fail():
        raise failure

    with _after_first(torch, torch.Tensor.zero_, fail), pytest.raises(RuntimeError) as error:
        ti.interop.torch_cuda_zero(x)
    assert error.value is failure and not isinstance(error.value, ti.interop.TorchCudaReservedWriteError)
    assert not x.count_nonzero()
