import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_latest_readback_mixed_fields_and_selected_rows():
    scalar = ti.field(ti.i32, shape=())
    offset = ti.field(ti.i32, shape=8, offset=-3)
    vectors = ti.Vector.field(3, ti.f32, shape=8)
    matrices = ti.Matrix.ndarray(2, 2, ti.f32, shape=8)
    counts = ti.ndarray(ti.i32, 8)
    odd = ti.ndarray(ti.u8, 3)

    @ti.kernel
    def update(m: ti.types.ndarray(dtype=ti.types.matrix(2, 2, ti.f32)),
               count: ti.types.ndarray(), step: ti.i32):
        scalar[None] = step
        for i in range(8):
            value = step * 10 + i
            offset[i - 3] = value
            vectors[i] = ti.Vector([1., 2., value + 0.5])
            m[i] = ti.Matrix([[1., 2.], [3., value + 0.5]])
            count[i] = value

    rows = np.array([6, 1, 6], np.int64)
    spec = [odd, scalar, (offset, rows), (vectors, slice(1, None, 3)),
            (matrices, rows), (counts, rows), counts, offset, vectors]
    with ti.interop.prepare_readback(spec, slots=2) as stream:
        rows[:] = 0
        assert stream.poll() is None
        saved = []
        for base in (0, 10):
            accepted = []
            for step in range(base + 1, base + 11):
                update(matrices, counts, step)
                if stream.submit():
                    accepted.append(step)
            update(matrices, counts, 99)
            ti.sync()
            sample = stream.poll()
            assert isinstance(sample, ti.interop.ReadbackSnapshot)
            assert sample.index == accepted[-1]
            saved.append(sample)
            assert stream.poll() is None
        stats = stream.stats()
        assert stats["submitted"] == stats["skipped"] + stats["superseded"] + 2 == 20
        assert stats["pending"] == 0
    for index, values in saved:
        v = index * 10 + np.arange(8)
        np.testing.assert_array_equal(values[0], [0, 0, 0])
        assert values[1].shape == () and values[1].item() == index
        np.testing.assert_array_equal(values[2], v[[6, 1, 6]])
        np.testing.assert_array_equal(values[3][:, 2], v[1::3] + 0.5)
        np.testing.assert_array_equal(values[4][:, 1, 1], v[[6, 1, 6]] + 0.5)
        np.testing.assert_array_equal(values[5], v[[6, 1, 6]])
        np.testing.assert_array_equal(values[6], v)
        np.testing.assert_array_equal(values[7], v)
        np.testing.assert_array_equal(values[8][:, 2], v + 0.5)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_latest_full_ring_never_waits_or_launches_a_gather(monkeypatch):
    src = ti.ndarray(ti.i32, 4)
    src.fill(42)

    class Pending:
        def done(self):
            return False

        def wait(self):
            pytest.fail("busy readback slot waited")

    with ti.interop.prepare_readback([(src, [1])], slots=1) as stream:
        assert stream.submit()
        original = stream._pending[0]
        stream._pending[0] = (*original[:2], Pending())
        try:
            with monkeypatch.context() as patch:
                patch.setattr(stream, "_enqueue", lambda _: pytest.fail("busy slot was overwritten"))
                assert not stream.submit()
                assert stream.poll() is None
        finally:
            stream._pending[0] = original
        ti.sync()
        assert stream.poll().values[0].item() == 42
        assert stream.submit()
    stream.close()
    with pytest.raises(RuntimeError, match="closed"):
        stream.submit()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_latest_readback_rejects_bad_bindings_and_reset():
    a = ti.ndarray(ti.i32, 4)
    for slots in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="slots"):
            ti.interop.prepare_readback([a], slots=slots)
    for rows in ([-1], [4], [], [1.2], [True], [[1]], slice(1, 1)):
        with pytest.raises(ValueError):
            ti.interop.prepare_readback([(a, rows)])
    with pytest.raises(ValueError):
        ti.interop.prepare_readback([])
    stream = ti.interop.prepare_readback([a])
    stream.submit()
    ti.reset()
    with pytest.raises(RuntimeError, match="reset"):
        stream.poll()
    stream.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_latest_preserves_one_ready_snapshot_under_pressure():
    src = ti.ndarray(ti.i32, 8)

    class Pending:
        def done(self):
            return False

    with ti.interop.prepare_readback([src], slots=2) as stream:
        src.fill(7)
        assert stream.submit()
        src.fill(9)
        assert stream.submit()
        ti.sync()
        newer = stream._pending[1]
        stream._pending[1] = (*newer[:2], Pending())
        try:
            assert not stream.submit()
            sample = stream.poll()
            assert sample.index == 1
            np.testing.assert_array_equal(sample.values[0], np.full(8, 7))
        finally:
            stream._pending[-1] = newer
        assert stream.poll().index == 2


@test_utils.test(arch=ti.cpu)
def test_cpu_selected_rows_large_and_small_arrays():
    rows = np.array([10, 3, 10, 0])
    small = ti.Vector.ndarray(2, ti.f32, shape=32)
    large = ti.ndarray(ti.i32, shape=131072)
    a = np.arange(64, dtype=np.float32).reshape(32, 2)
    b = np.arange(131072, dtype=np.int32)
    small.from_numpy(a)
    large.from_numpy(b)
    with ti.interop.prepare_readback([(small, rows), (large, rows), (small, slice(None, None, -1))]) as stream:
        assert stream.submit()
        sample = stream.poll()
        np.testing.assert_array_equal(sample.values[0], a[rows])
        np.testing.assert_array_equal(sample.values[1], b[rows])
        np.testing.assert_array_equal(sample.values[2], a[::-1])
