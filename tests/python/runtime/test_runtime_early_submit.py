import threading

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@ti.kernel
def _write(a: ti.types.ndarray(dtype=ti.i32, ndim=1), value: ti.i32):
    for i in a:
        a[i] = value + i


def _queue_calls():
    return ti.lang.impl.get_runtime().prog._debug_vulkan_queue_submission_stats()["queue_submit_calls"]


def test_submit_pending_requires_an_active_program():
    ti.reset()
    with pytest.raises(RuntimeError, match="requires ti.init"):
        ti.runtime.submit_pending()


@test_utils.test(arch=ti.vulkan, gfx_cmdlist_lazy_submit=True, gfx_cmdlist_max_dispatches=10000)
def test_submit_pending_preserves_snapshot_and_creates_no_empty_markers():
    a = ti.ndarray(ti.i32, 8)
    _write(a, 7)
    ticket = ti.interop.readback_batch([a])
    _write(a, 31)
    before = _queue_calls()
    syncs = ti.runtime.stats().synchronization
    assert ti.runtime.submit_pending() is True
    assert ti.runtime.submit_pending() is False
    assert _queue_calls() == before + 1
    after = ti.runtime.stats().synchronization
    assert (after.program_syncs, after.completion_waits) == (syncs.program_syncs, syncs.completion_waits)
    np.testing.assert_array_equal(ticket.wait()[0], np.arange(8) + 7)
    np.testing.assert_array_equal(a.to_numpy(), np.arange(8) + 31)


@test_utils.test(arch=[ti.cpu, ti.cuda])
def test_submit_pending_on_eager_backends():
    a = ti.ndarray(ti.i32, 8)
    _write(a, 12)
    before = ti.runtime.stats().synchronization
    assert ti.runtime.submit_pending() is False
    after = ti.runtime.stats().synchronization
    assert (after.program_syncs, after.completion_waits) == (before.program_syncs, before.completion_waits)
    np.testing.assert_array_equal(a.to_numpy(), np.arange(8) + 12)


@test_utils.test(arch=ti.vulkan, gfx_cmdlist_lazy_submit=True, gfx_cmdlist_max_dispatches=10000)
def test_hint_preserves_submission_transaction_on_both_threads():
    a = ti.ndarray(ti.i32, 8)
    _write(a, 0)
    ti.sync()
    program = ti.lang.impl.get_runtime().prog
    transaction = program._begin_runtime_submission_transaction()
    result = []
    worker = threading.Thread(target=lambda: result.append(ti.runtime.submit_pending()))
    try:
        _write(a, 17)
        before = _queue_calls()
        assert ti.runtime.submit_pending() is False
        worker.start()
        worker.join(2)
        assert result == [False]
        assert _queue_calls() == before
    finally:
        transaction._finish().wait()
    np.testing.assert_array_equal(a.to_numpy(), np.arange(8) + 17)


@test_utils.test(arch=ti.vulkan, gfx_cmdlist_lazy_submit=True, gfx_cmdlist_max_dispatches=10000)
def test_only_cold_jit_lowering_advances_eager_work(monkeypatch):
    a = ti.ndarray(ti.i32, 8)

    @ti.kernel
    def scale(a: ti.types.ndarray(dtype=ti.i32, ndim=1), factor: ti.template()):
        for i in a:
            a[i] *= factor

    _write(a, 2)
    start = _queue_calls()
    kernel = scale._primal
    observed = []
    lower = kernel._materialize_uncached

    def inspect(*args, **kwargs):
        observed.append(_queue_calls() - start)
        return lower(*args, **kwargs)

    monkeypatch.setattr(kernel, "_materialize_uncached", inspect)
    kernel.ensure_compiled(a, 7, _for_aot=True)
    scale(a, 3)
    scale(a, 3)
    assert observed == [0, 1]
    assert _queue_calls() == start + 1
    np.testing.assert_array_equal(a.to_numpy(), (np.arange(8) + 2) * 9)
