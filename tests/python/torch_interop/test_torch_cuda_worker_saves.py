"""Joined worker forwards participate only in an explicit protected group."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joined_worker_saves_span_nested_hooks_and_repeated_backward():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_group_workers"]
    caller, left, right = [torch.cuda.Stream() for _ in range(3)]
    inner = []

    def module(x, w):
        with ti.interop.torch_cuda_saved_values() as own:
            inner.append(own)
            torch.cuda._sleep(300000)
            return (x * w).sum()

    with torch.cuda.stream(caller):
        x = torch.full((64,), 3.0, device="cuda", requires_grad=True)
        w = torch.full((64,), 2.0, device="cuda")
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            image = x.square()
            with ti.interop.torch_cuda_workers(saves=group) as workers:
                a = workers.apply(left, module, image, w)
                b = workers.apply(right, module, image, w)
                workers.join(a)
                with pytest.raises(RuntimeError, match="Finish the workers"), group.consume():
                    pytest.fail("open worker group")
            loss = a + 2 * b
        assert [s.saved_count for s in inner] == [1, 1]
        assert group.saved_count == 3 and group.snapshot_bytes == 0
        with torch.cuda.stream(left), pytest.raises(RuntimeError, match="collecting"), group.consume():
            pytest.fail("wrong backward stream")
        for retain in (True, False):
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(w)
            with group.consume():
                (grad,) = torch.autograd.grad(loss, x, retain_graph=retain)
            assert grad.eq(36).all()
        ti.interop.torch_cuda_zero(w)
        assert not w.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_forward_snapshot_and_late_selection_are_distinct():
    torch = _torch()
    caller, worker = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(caller):
        x = torch.full((16,), 3.0, device="cuda", requires_grad=True)
        w = torch.full((16,), 2.0, device="cuda")
        keep = torch.full_like(w, 5)
        with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(w,)) as group:
            image = x.square()
            with ti.interop.torch_cuda_workers(saves=group) as workers:
                a = workers.apply(worker, torch.mul, image, w)
                b = workers.apply(worker, torch.mul, image, keep)
            loss = (a + b).sum()
        assert group.snapshot_count == 1 and group.snapshot_bytes == w.nbytes
        ti.interop.torch_cuda_zero(w)
        with ti.interop.torch_cuda_pipeline() as pipe:
            with pytest.raises(RuntimeError, match="worker save"):
                pipe.snapshot_saved([group], before_writing=(x, keep))
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(x.detach())
            assert pipe.snapshot_saved([group], before_writing=(x,)) == x.nbytes
        ti.interop.torch_cuda_zero(x.detach())
        with group.consume():
            (grad,) = torch.autograd.grad(loss, x)
        assert grad.eq(42).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_collection_rejects_unrelated_scopes_and_undeclared_switches():
    torch = _torch()
    stream, wrong = torch.cuda.Stream(), torch.cuda.Stream()
    group = ti.interop.torch_cuda_saved_group
    workers = ti.interop.torch_cuda_workers
    x = torch.ones(16, device="cuda", requires_grad=True)
    with pytest.raises(TypeError, match="protected"), workers(saves=object()):
        pytest.fail("invalid group")
    for context in (group(), ti.interop.torch_cuda_saved_values()):
        with context as invalid, pytest.raises(RuntimeError, match="protected"), workers(saves=invalid):
            pytest.fail("unprotected or standalone hooks")
    with group(protect=True) as saves:
        with torch.cuda.stream(wrong), pytest.raises(RuntimeError, match="collecting"), workers(saves=saves):
            pytest.fail("wrong owner")
        with group(protect=True), pytest.raises(RuntimeError, match="sole"), workers(saves=saves):
            pytest.fail("ambiguous enclosing groups")
        with pytest.raises(RuntimeError, match="same device"), workers() as plain:
            plain.apply(stream, torch.square, x)
        with workers(saves=saves) as active:
            with pytest.raises(RuntimeError, match="previous workers"), workers(saves=saves):
                pytest.fail("overlapping workers")
            with active.on(stream):
                with torch.cuda.stream(wrong), pytest.raises(RuntimeError, match="same device"):
                    x.square()
        with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="same device"):
            x.square()
        value = x.square()
    with pytest.raises(RuntimeError, match="protected"), workers(saves=saves):
        pytest.fail("closed collector")
    with saves.consume():
        assert torch.autograd.grad(value.sum(), x)[0].eq(2).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_partial_worker_failure_keeps_graph_and_restores_owner(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(32, device="cuda", requires_grad=True)
    w = torch.full_like(x, 4)
    retained = []
    markers = []
    record = torch.cuda.Stream.record_event

    def partial(v, weight):
        retained.append(v * weight)
        torch.cuda._sleep(500000)
        markers.append(record(worker))
        raise ArithmeticError("partial launch")

    def fail_marker(stream):
        if stream == worker:
            raise LookupError("marker")
        return record(stream)

    with ti.interop.torch_cuda_saved_group(protect=True) as saves:
        value = x.view_as(x)
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="marker"):
            patch.setattr(torch.cuda.Stream, "record_event", fail_marker)
            with ti.interop.torch_cuda_workers(saves=saves) as workers:
                workers.apply(worker, partial, value, w)
        assert markers[0].query()
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(w)
        loss = retained[0].sum() + x.square().sum()
    assert saves.saved_count == 2
    with saves.consume():
        assert torch.autograd.grad(loss, x)[0].eq(6).all()
    ti.interop.torch_cuda_zero(w)
