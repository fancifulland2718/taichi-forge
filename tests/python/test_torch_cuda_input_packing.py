"""Opt-in layout copies follow the original CUDA data dependencies."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_input_packing_sees_prior_commands_and_counts_actual_copies():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["input_packing"]

    @ti.kernel
    def fill(a: ti.types.ndarray(ti.f32, 1), value: ti.f32):
        for i in a:
            a[i] = value

    @ti.kernel
    def add(
        scale: ti.template(),
        a: ti.types.ndarray(ti.f32, 1),
        b: ti.types.ndarray(ti.f32, 1),
        dst: ti.types.ndarray(ti.f32, 1),
    ):
        for i in dst:
            dst[i] = scale * a[i] + b[i]

    launch = ti.interop.launch_torch_batch
    assert launch([]) is None and launch([], pack_inputs=True) == 0
    with pytest.raises(TypeError, match="bool"):
        launch([], pack_inputs="false")
    with torch.cuda.stream(torch.cuda.Stream()):
        bank = torch.zeros(128, device="cuda")
        x = bank[1::2]
        first = torch.zeros_like(x)
        last = torch.empty_like(first)
        commands = [
            (fill, (bank, 2.0)),
            (add, (2, x, x, first)),
            (fill, (bank, 5.0)),
            (add, (2, x, x, last)),
        ]
        with pytest.raises(BufferError, match="compact"):
            launch(commands)
        torch.testing.assert_close(bank, torch.zeros_like(bank))
        assert launch(iter(commands), pack_inputs=True) == 2 * x.nbytes
        torch.testing.assert_close(first, torch.full_like(first, 6))
        torch.testing.assert_close(last, torch.full_like(last, 15))
        expanded = first[:1].expand_as(first)
        assert launch([(add, (2, expanded, first, last))], pack_inputs=True) == first.nbytes
        torch.testing.assert_close(last, torch.full_like(last, 18))
        assert launch([(add, (2, first, first, last))], pack_inputs=True) == 0
        assert launch([(fill, (bank, 7.0))]) is None


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_input_packing_rejects_unknown_effects_output_alias_and_partial_launch(monkeypatch):
    torch = _torch()

    @ti.kernel
    def transform(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i] + 1

    @ti.kernel
    def opaque(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i] + ti.random()

    bank = torch.ones(128, device="cuda")
    x = bank[::2]
    alias = torch.from_dlpack(bank)[64:]
    out = torch.zeros_like(x)
    copies = []
    original = torch.Tensor.copy_

    def trace(dst, source, *args, **kwargs):
        copies.append(source)
        return original(dst, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", trace)
    for bad, reason in (
        ((transform, (out, x)), "read-only"),
        ((transform, (x, alias)), "overlaps"),
        ((opaque, (x, out)), "read-only"),
    ):
        with pytest.raises(BufferError, match=reason):
            ti.interop.launch_torch_batch([(transform, (x, out)), bad], pack_inputs=True)
    with pytest.raises(ValueError, match="detached"):
        ti.interop.launch_torch_batch([(transform, (x.detach().requires_grad_(), out))], pack_inputs=True)
    with ti.interop.torch_cuda_access(writes=(alias,)):
        with pytest.raises(RuntimeError, match="external write"):
            ti.interop.launch_torch_batch([(transform, (x, out))], pack_inputs=True)
    assert not copies
    torch.testing.assert_close(out, torch.zeros_like(out))
    torch.testing.assert_close(bank, torch.ones_like(bank))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_packs_after_last_writer_and_keeps_backward_input_protected():
    torch = _torch()

    @ti.kernel
    def total(a: ti.types.ndarray(ti.math.vec2, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = a[i][0] + a[i][1]

    @ti.kernel
    def overwrite(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = -1

    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 128)
    tensor = ti.interop.torch_cuda_view(bank)
    tensor.fill_(2)
    x = tensor.view(2, 64).t()
    tail = tensor[64:]
    out = torch.zeros(64, device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(owner), pipe.access(writes=(tail,)):
            with ti.interop.torch_cuda_workers() as workers:
                with workers.on(side):
                    torch.cuda._sleep(2000000)
                    tail.fill_(3)
        with pytest.raises(BufferError, match="overlaps"):
            pipe.launch_batch([(total, (x, bank))], pack_inputs=True)
        assert pipe.launch_batch([(total, (x, out))], pack_inputs=True) == x.nbytes
        with torch.cuda.stream(side), pipe.access(writes=(tail,)):
            tail.fill_(4)
    torch.testing.assert_close(out, torch.full_like(out, 5))
    weight = torch.ones_like(x, requires_grad=True)
    with ti.interop.torch_cuda_saved_values() as saves:
        loss = (weight * x).sum()
    assert ti.interop.launch_torch_batch([(total, (x, out))], pack_inputs=True) == x.nbytes
    with pytest.raises(RuntimeError, match="saved for backward"):
        ti.interop.launch_torch_batch([(overwrite, (tail,))], pack_inputs=True)
    with saves.consume():
        (grad,) = torch.autograd.grad(loss, weight)
    torch.testing.assert_close(out, torch.full_like(out, 6))
    torch.testing.assert_close(grad[:, 0], torch.full_like(tail, 2))
    torch.testing.assert_close(grad[:, 1], torch.full_like(tail, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_packing_reuses_storage_across_commands_but_preserves_distinct_operands(monkeypatch):
    torch = _torch()

    @ti.kernel
    def combine(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in out:
            out[i] += 2 * a[i] - b[i]

    x = torch.arange(128, dtype=torch.float32, device="cuda")
    left, right = x[::2], x[1::2]
    out = torch.zeros_like(left)
    addresses = []
    original = torch.Tensor.copy_

    def trace(dst, src, *args, **kwargs):
        if src is left or src is right:
            addresses.append(dst.data_ptr())
        return original(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", trace)
    ops = [(combine, (left, right, out)), (combine, (right, left, out))] * 8
    assert ti.interop.launch_torch_batch(ops, pack_inputs=True) == 16 * x.nbytes
    assert len(addresses) == 32 and len(set(addresses)) == 2
    torch.testing.assert_close(out, 8 * (left + right))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pack_exception_returns_already_submitted_work(monkeypatch):
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in out:
            out[i] = src[i]

    default = torch.cuda.default_stream()
    caller = torch.cuda.Stream()
    original = torch.Tensor.copy_

    def fail(dst, src, *args, **kwargs):
        if src is view:
            assert torch.cuda.current_stream() == default
            raise LookupError("pack failure")
        return original(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail)
    with torch.cuda.stream(caller):
        bank = torch.ones(128, device="cuda")
        view = bank[::2]
        out = torch.zeros_like(bank)
        other = torch.zeros_like(view)
        torch.cuda._sleep(2000000)
        with pytest.raises(LookupError, match="pack failure"):
            ti.interop.launch_torch_batch([(copy, (bank, out)), (copy, (view, other))], pack_inputs=True)
        assert torch.cuda.current_stream() == caller
        torch.testing.assert_close(out, bank)
        torch.testing.assert_close(other, torch.zeros_like(other))
