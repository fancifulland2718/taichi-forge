"""Separate completed private state from the lifetime of a shared publication."""

from weakref import ref

import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("end", ["submit", "discard", "partial", "prep_marker", "submit_marker"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_command_collection_preserves_sibling_and_uses_actual_tail(monkeypatch, end):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    worker, prep, late = [torch.cuda.Stream() for _ in range(3)]
    x = torch.ones(32, device="cuda")
    refs, closed = [], []

    def build(v):
        fail_after_launch = bool(refs) and end == "partial"
        y = v + 1

        def launch():
            y.add_(v)
            if fail_after_launch:
                raise ArithmeticError("partial")
            return y

        refs.append(ref(launch))
        return launch

    def fail(*args):
        raise LookupError("marker")

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        t = q.final_borrow(worker, lambda a: a, x, cleanup=lambda: closed.append(1))
        with q.readers(t) as readers:
            sibling = readers.prepare(prep, build)
            if end == "prep_marker":
                with monkeypatch.context() as patch, pytest.raises(LookupError):
                    patch.setattr(torch.cuda.Stream, "record_event", fail)
                    readers.prepare(prep, build)
            else:
                token = readers.prepare(prep, build)
        prep.synchronize()
        if end != "prep_marker":
            assert q.collect() == 0 and all(f() is not None for f in refs)
            if end == "discard":
                q.discard(token)
            elif end == "partial":
                with pytest.raises(ArithmeticError):
                    q.submit(token, stream=late)
            elif end == "submit_marker":
                with monkeypatch.context() as patch, pytest.raises(LookupError):
                    patch.setattr(torch.cuda.Stream, "record_event", fail)
                    q.submit(token, stream=late)
            else:
                result = q.submit(token, stream=late)

        # Incomplete or failing queries must keep the command. The queue
        # cannot free a slot while the sibling has yet to be submitted.
        marker_type = torch.cuda.Stream if end.endswith("marker") else torch.cuda.Event
        with monkeypatch.context() as patch:
            patch.setattr(marker_type, "query", fail)
            with pytest.raises(LookupError):
                q.collect()
            patch.setattr(marker_type, "query", lambda self: False)
            assert q.collect() == 0 and refs[1]() is not None
        late.synchronize()
        assert q.collect() == 0 and q.pending == 1 and not closed
        assert refs[0]() is not None and refs[1]() is None
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(x)
        with pytest.raises(RuntimeError, match="full"):
            q.defer(lambda: None)
        if end == "submit":
            assert result.join().eq(3).all()
        last = q.submit(sibling, stream=late)
    assert closed == [1] and last.join().eq(3).all()
    assert refs[0]() is None
