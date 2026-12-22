"""Publish all native destinations of a worker operation together."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sort_publishes_values_and_indices_together():
    torch = _torch()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    slots = ti.ndarray(ti.f32, 4), ti.ndarray(ti.i64, 4)
    aliases = tuple(map(ti.interop.torch_cuda_view, slots))

    def sort(x, *, out):
        assert all(t.is_set_to(v) for t, v in zip(out, aliases))
        torch.cuda._sleep(1000000)
        return torch.sort(x, stable=True, out=out)

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as group:
        x = torch.tensor([2.0, 1.0, 1.0, -1.0], device="cuda")
        values, order = group.apply(side, sort, x, out=slots)
        assert group.join_reads(x) == 1
        x.fill_(5)
        for slot in slots:
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(
                reads=(slot,)
            ):
                pytest.fail("a read join published a write")
        group.join(order)
        with ti.interop.torch_cuda_access(reads=slots) as (a, b):
            assert a.tolist() == [-1, 1, 1, 2]
            assert b.tolist() == [3, 1, 2, 0]
        again = group.apply(side, sort, x, out=slots)
        for stale in (values, order, *aliases):
            with pytest.raises(ValueError, match="original pending"):
                group.join(stale)
        group.join(again.values)
    assert aliases[0].eq(5).all() and aliases[1].tolist() == list(range(4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_second_target_conflict_releases_first_without_consuming_ticket():
    torch = _torch()
    stream = torch.cuda.Stream()
    a, b = (ti.ndarray(ti.f32, 8) for _ in range(2))
    x = torch.ones(8, device="cuda")
    ticket = ti.interop.defer_torch_cuda_read(x)

    def unexpected(*args, **kwargs):
        pytest.fail("operation dispatched during validation")

    def pair(t, *, out):
        return torch.neg(t, out=out[0]), torch.square(t, out=out[1])

    with ti.interop.torch_cuda_workers() as workers:
        for invalid in ((), (a, x), (a, b, a)):
            with pytest.raises((TypeError, ValueError), match="Worker out"):
                workers.apply(stream, unexpected, ticket, out=invalid)
        old = workers.apply(stream, torch.neg, x, out=b)
        with pytest.raises(RuntimeError, match="active external write"):
            workers.apply(stream, unexpected, ticket, out=(a, b))
        assert not ticket.closed
        with ti.interop.torch_cuda_access(writes=(a,)) as (free,):
            free.zero_()
        workers.join(old)
        first, second = workers.apply(stream, pair, ticket, out=(a, b))
        assert ticket.closed
        workers.join(first, second)
        assert first.eq(-1).all() and second.eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_invalid_tuple_keeps_all_reservations_after_dispatch():
    torch = _torch()
    side = torch.cuda.Stream()
    slots = ti.ndarray(ti.f32, 8), ti.ndarray(ti.f32, 8)
    x = torch.ones(8, device="cuda")

    def broken(t, *, out):
        out[0].copy_(t)
        if fault == "partial":
            raise LookupError("partial")
        if fault == "reverse":
            return out[::-1]
        if fault == "rebind":
            out[1].set_(torch.zeros_like(t))
            return out
        return out[:1]

    for fault in ("partial", "reverse", "rebind", "short"):
        with ti.interop.torch_cuda_workers() as group:
            ticket = ti.interop.defer_torch_cuda_read(x)
            with pytest.raises(LookupError if fault == "partial" else ValueError, match="partial|original worker out"):
                group.apply(side, broken, ticket, out=slots)
            assert ticket.closed
            for slot in slots:
                with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(
                    reads=(slot,)
                ):
                    pytest.fail("published a failed call")
        with ti.interop.torch_cuda_access(writes=slots) as (a, b):
            assert a.eq(1).all()
            a.zero_()
            b.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_pair_keeps_l1_zero_and_next_float_distinct_through_reverse_backward():
    torch = _torch()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    slots = ti.ndarray(ti.f32, 16), ti.ndarray(ti.f32, 16)

    def neighbors(x, y, *, out):
        return out[0].copy_(x), torch.nextafter(x, y, out=out[1])

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as workers:
        x = torch.full((16,), 0.5, device="cuda")
        y = torch.ones_like(x)
        weight = y.clone().requires_grad_()
        pair = workers.apply(side, neighbors, x, y, out=slots)
        workers.join(pair[0])
        with ti.interop.torch_cuda_access(reads=slots) as (exact, above):
            with ti.interop.torch_cuda_saved_group(protect=True) as first:
                zero = (weight * exact - x).abs().mean()
            with ti.interop.torch_cuda_saved_group(protect=True) as second:
                positive = (weight * above - x).abs().mean()

        ticket = ti.interop.defer_torch_cuda_read(x)
        with second.consume():
            (slope,) = torch.autograd.grad(positive, weight)
        torch.testing.assert_close(slope, torch.nextafter(x, y) / x.numel(), atol=0, rtol=0)
        # The second destination still holds a value for the older graph.
        with pytest.raises(RuntimeError, match="saved for backward"):
            workers.apply(side, neighbors, ticket, y, out=slots[::-1])
        assert not ticket.closed
        with first.consume():
            (flat,) = torch.autograd.grad(zero, weight)
        assert flat.eq(0).all()
        newer = workers.apply(side, neighbors, ticket, y, out=slots[::-1])
        workers.join(newer[1])
        assert ticket.closed
        with ti.interop.torch_cuda_access(reads=slots) as (a, b):
            assert a.gt(b).all()
