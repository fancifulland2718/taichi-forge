import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_ordered_readback_retains_transient_fault_and_retries_same_step():
    state = ti.ndarray(ti.i32, 2)

    @ti.kernel
    def update(x: ti.types.ndarray(), step: ti.i32):
        x[0] = step
        x[1] = ti.cast(step == 2, ti.i32)

    saved = []
    calls = []
    with ti.interop.prepare_readback([state], delivery="ordered") as stream:
        assert stream.wait_next() is None
        for i in range(1, 10):
            update(state, i)
            if i > 3:
                with pytest.raises(BufferError, match="full"):
                    stream.submit(before_capture=lambda: calls.append(-1))
                saved.append(stream.wait_next())
            assert stream.submit(before_capture=lambda: calls.append(i))
        ti.sync()
        with pytest.raises(BufferError, match="Unread"):
            stream.close()
        saved.extend([stream.poll(), stream.wait_next(), stream.poll()])
        assert stream.wait_next() is stream.poll() is None
        assert stream.stats() == dict(submitted=9, delivered=9, pending=0,
                                      skipped=0, superseded=0, discarded=0, packet_bytes=8)
    assert calls == list(range(1, 10))
    for i, snapshot in enumerate(saved, 1):
        assert snapshot.index == i
        np.testing.assert_array_equal(snapshot.values[0], [i, int(i == 2)])


@test_utils.test(arch=[ti.cpu], debug=False)
def test_ordered_head_and_cleanup():
    state = ti.ndarray(ti.i32, 1)
    with pytest.raises(ValueError, match="delivery"):
        ti.interop.prepare_readback([state], delivery="unknown")
    with ti.interop.prepare_readback([state]) as latest:
        with pytest.raises(RuntimeError, match="ordered"):
            latest.wait_next()
    with ti.interop.prepare_readback([state], delivery="ordered") as stream:
        class Pending:
            waited = False

            def done(self):
                return False

            def wait(self):
                self.waited = True

        fence = Pending()
        stream.submit()
        stream.submit()
        stream._pending[0] = (*stream._pending[0][:2], fence)
        assert stream.poll() is None
        assert not fence.waited
        assert stream.wait_next().index == 1 and fence.waited
        assert stream.poll().index == 2

    with pytest.raises(ValueError, match="producer"):
        with ti.interop.prepare_readback([state], delivery="ordered") as stream:
            stream.submit()
            raise ValueError("producer")
    with pytest.raises(RuntimeError, match="closed"):
        stream.poll()
    with ti.interop.prepare_readback([state], delivery="ordered") as stream:
        stream.submit()
        stream.close(discard=True)
    assert stream.stats()["discarded"] == 1
    assert stream.stats()["superseded"] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_ordered_readback_at_slot_limit():
    state = ti.ndarray(ti.i32, 1)
    with pytest.raises(ValueError, match="256"):
        ti.interop.prepare_readback([state], slots=257, delivery="ordered")

    @ti.kernel
    def advance(x: ti.types.ndarray(), value: ti.i32):
        x[0] = value

    with ti.interop.prepare_readback([state], slots=np.int64(256), delivery="ordered") as stream:
        for step in range(1, 257):
            advance(state, step)
            stream.submit()
        with pytest.raises(BufferError):
            stream.submit()
        assert stream.stats()["pending"] == 256
        for step in range(1, 257):
            sample = stream.wait_next()
            assert sample.index == step
            assert sample.values[0].item() == step
        assert stream.stats()["pending"] == 0
