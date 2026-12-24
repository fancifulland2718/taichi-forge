"""An unpublished worker result can already be saved by its own forward."""

import gc
import weakref

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_publishes_saved_activation_after_join_only():
    torch = _torch()
    stream = torch.cuda.Stream()
    x = torch.zeros(32, device="cuda", requires_grad=True)
    seen = []

    def activation(t):
        y = t.sigmoid()
        seen.append(y.data_ptr())
        return y, y.square().sum()

    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        with ti.interop.torch_cuda_workers(saves=group) as workers:
            y, loss = workers.apply(stream, activation, x)
            assert seen == [y.data_ptr()]
            assert workers.join_reads(x) == 1
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(y,)):
                pytest.fail("returning inputs must not publish the activation")
            workers.join(loss)
            with ti.interop.torch_cuda_access(reads=(y,)):
                observed = y.detach().clone()
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(y.detach())
    assert group.saved_count == 2 and group.snapshot_bytes == 0
    for retain in (True, False):
        with group.consume():
            (grad,) = torch.autograd.grad(loss, x, retain_graph=retain)
        torch.testing.assert_close(grad, torch.full_like(x, 0.25))
    ti.interop.torch_cuda_zero(y.detach())
    assert observed.eq(0.5).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_nested_forward_preserves_only_saved_slice_after_publication():
    torch = _torch()
    owner, child = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(32, device="cuda", requires_grad=True)
    groups = []

    def outer(t):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            image = t * 3
            with ti.interop.torch_cuda_workers(saves=group) as inner:
                score = inner.apply(child, torch.square, image[8:16])
            return image, score.sum()

    with ti.interop.torch_cuda_workers() as workers:
        image, loss = workers.apply(owner, outer, x)
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(image,)):
            pytest.fail("outer publication was not joined")
        with pytest.raises(RuntimeError, match="active external write"):
            groups[0].call_backward(lambda: pytest.fail("ran before join"))
    # Byte admission is independent of Torch's shared version counter.
    with ti.interop.torch_cuda_access(writes=(image[:8].detach(),)):
        pass
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.torch_cuda_zero(image[8:9].detach())
    (grad,) = groups[0].call_backward(lambda: torch.autograd.grad(loss, x))
    torch.testing.assert_close(grad[8:16], torch.full_like(grad[8:16], 18))
    assert not grad[:8].count_nonzero()
    ti.interop.torch_cuda_zero(image.detach())


@pytest.mark.parametrize("conflict", ["earlier", "pending", "expired", "foreign"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_saves_never_cover_other_loans(conflict):
    torch = _torch()
    stream = torch.cuda.Stream()
    x = torch.ones(32, device="cuda", requires_grad=True)
    kept = []
    pending = []
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        if conflict == "earlier":
            kept.append(x[4:6].square())

        def forward():
            y = x if conflict == "earlier" else x * 3
            actual = torch.from_dlpack(y.detach()).requires_grad_() if conflict == "foreign" else y
            saved = actual.square()
            if conflict == "expired":
                del saved
            else:
                kept.append(saved)
            if conflict in ("pending", "expired"):
                pending.append(ti.interop.defer_torch_cuda_read(y[4:6].detach()))
            return y

        with ti.interop.torch_cuda_workers(saves=group) as workers:
            with pytest.raises(RuntimeError, match="reserved"):
                workers.apply(stream, forward)
    for token in pending:
        assert not token.closed
        token.close()
    kept.clear()
    ti.interop.torch_cuda_zero(x.detach())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_publication_reserves_before_registration_and_releases_after_failed_join(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(16, device="cuda", requires_grad=True)
    register = torch.Tensor.record_stream
    registered = []

    def record(t, stream):
        if stream != worker:
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(t,)):
                pytest.fail("publication visible inside allocator callback")
            registered.append(t.data_ptr())
        register(t, stream)

    def fail(*args):
        raise LookupError("interrupted join")

    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        with ti.interop.torch_cuda_workers(saves=group) as workers:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "record_stream", record)
                y = workers.apply(worker, torch.exp, x)
                patch.setattr(torch.cuda.Stream, "wait_event", fail)
                with pytest.raises(LookupError, match="interrupted"):
                    workers.join(y)
                with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(y,)):
                    pytest.fail("failed join released the output")
            assert registered == [y.data_ptr()]
            workers.join(y)
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(y.detach())
    storage = weakref.ref(y.untyped_storage())
    del y
    gc.collect()
    assert storage() is None


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_checks_all_saves_after_last_storage_callback(monkeypatch):
    torch = _torch()
    x = torch.ones(64, device="cuda", requires_grad=True)
    worker = torch.cuda.Stream()
    storage = torch.Tensor.untyped_storage
    pending = []
    outputs = []
    visits = []

    def probe(t):
        result = storage(t)
        if outputs and t is outputs[1]:
            visits.append(t.data_ptr())
            # The initial ownership and range checks have both run.
            if len(visits) == 3:
                pending.append(ti.interop.defer_torch_cuda_read(outputs[0].detach()))
        return result

    def forward(value):
        outputs.extend((value.sigmoid(), value.exp()))
        return tuple(outputs)

    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        with ti.interop.torch_cuda_workers(saves=group) as workers:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "untyped_storage", probe)
                with pytest.raises(RuntimeError, match="reserved"):
                    workers.apply(worker, forward, x)
    assert len(pending) == 1 and not pending[0].closed
    pending[0].close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_worker_output_keeps_fence_when_registration_fails(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_saved_outputs"]
    stream = torch.cuda.Stream()
    x = torch.ones(32, device="cuda", requires_grad=True)
    register = torch.Tensor.record_stream
    kept = []

    def fail(t, destination):
        if destination != stream:
            kept.append(t)
            raise LookupError("result registration")
        register(t, destination)

    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        with ti.interop.torch_cuda_workers(saves=group) as workers:
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "record_stream", fail)
                with pytest.raises(LookupError, match="registration"):
                    workers.apply(stream, torch.sigmoid, x)
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=kept):
                pytest.fail("partially registered result is still in flight")
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.torch_cuda_zero(kept[0].detach())
    with group.consume():
        (grad,) = torch.autograd.grad(kept[0].sum(), x)
    ti.interop.torch_cuda_zero(kept[0].detach())
    assert grad.gt(0).all()

@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_output_saved_only_by_workspace_marker():
    torch = _torch()
    stream = torch.cuda.Stream()
    groups = []

    class Weighted(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, image):
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, (image,), fixed_reads=(image,))
            return x * image

        @staticmethod
        def backward(ctx, dy):
            return ctx.state.call(ctx, lambda workspace, saved, v: v * workspace[0], dy), None

    def render(x):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            image = x.detach() + 3
            return image, Weighted.apply(x, image)

    x = torch.ones(16, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_workers() as workers:
        image, y = workers.apply(stream, render, x)
        assert not groups[0].saved_count
        workers.join(y)
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.torch_cuda_zero(image)
    (grad,) = groups[0].call_backward(lambda: torch.autograd.grad(y.sum(), x))
    ti.interop.torch_cuda_zero(image)
    torch.testing.assert_close(grad, torch.full_like(x, 4))


@pytest.mark.parametrize("backward_first", [True, False])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_keeps_previous_borrow_and_new_backward_independent(backward_first):
    torch = _torch()
    caller, recycled, reader = (torch.cuda.Stream() for _ in range(3))
    completed = torch.cuda.Event()
    releases = []

    def retire():
        assert completed.query()
        releases.append(True)

    def forward(x):
        y = x * 3
        return y, y.square().sum()

    with torch.cuda.stream(caller), ti.interop.torch_cuda_retirements(limit=1) as queue:
        previous = torch.arange(64, dtype=torch.float32, device="cuda")
        ticket = queue.final_borrow(recycled, lambda value: value[1::2], previous, cleanup=retire)
        x = torch.ones_like(previous, requires_grad=True)

        # This worker now computes the next step. Joining its later result
        # cannot complete a consumer that has yet to use the earlier ticket.
        with ti.interop.torch_cuda_saved_group(protect=True) as saves:
            with ti.interop.torch_cuda_workers(saves=saves) as workers:
                image, loss = workers.apply(recycled, forward, x)
                workers.join(loss)
        assert queue.collect() == 0 and not releases
        for value in (previous, image.detach()):
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(value)

        def backward():
            with saves.consume():
                (grad,) = torch.autograd.grad(loss, x)
            ti.interop.torch_cuda_zero(image.detach())
            return grad

        def consume_previous():
            with pytest.raises(LookupError, match="after read"):
                with torch.cuda.stream(reader), queue.consume(ticket) as (view,):
                    assert view.data_ptr() == previous[1:].data_ptr()
                    observed = view.clone()
                    observed.record_stream(caller)
                    completed.record()
                    raise LookupError("after read")
            queue.drain()
            assert releases == [True]
            ti.interop.torch_cuda_zero(previous)
            return observed

        if backward_first:
            grad = backward()
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(previous)
            observed = consume_previous()
        else:
            observed = consume_previous()
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(image.detach())
            grad = backward()
        torch.testing.assert_close(grad, torch.full_like(x, 18), rtol=0, atol=0)
        torch.testing.assert_close(observed, torch.arange(1, 64, 2, dtype=x.dtype, device=x.device), rtol=0, atol=0)
    assert releases == [True]
