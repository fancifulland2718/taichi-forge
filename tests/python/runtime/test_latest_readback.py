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
                assert not stream.submit(before_capture=lambda: pytest.fail("prepared a skipped sample"))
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
    for slots in (True, 0, -1, 1.5, 257, np.uint64(257)):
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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_field_packet_preserves_shapes_and_slot_ownership():
    scalar = ti.field(ti.f32, shape=65)
    velocity = ti.Vector.field(3, ti.f32, shape=64)
    normal = ti.Vector.field(4, ti.f32, shape=64)

    @ti.kernel
    def advance(step: ti.i32):
        for i in scalar:
            scalar[i] = i - step
        for i in velocity:
            velocity[i] = ti.Vector([step, i, 0.5])
            normal[i] = ti.Vector([step + i, -0.5, 2., 3.])

    sources = (velocity, scalar, normal, velocity)
    with ti.interop.prepare_readback(sources, slots=1) as stream:
        assert len(stream._arrays) == len(stream._gathers) == 1
        assert stream.stats()["packet_bytes"] == (64 * 10 + 65) * 4
        samples = []
        for step in (3, 7):
            assert stream.submit(before_capture=lambda: advance(step))
            advance(99)
            ti.sync()
            samples.append(stream.poll())
    for sample, step in zip(samples, (3, 7)):
        v, s, n, again = sample.values
        assert v.shape == (64, 3) and n.shape == (64, 4)
        assert v.dtype == s.dtype == n.dtype == np.float32
        np.testing.assert_array_equal(v[:, 0], np.full(64, step))
        np.testing.assert_array_equal(v[:, 1], np.arange(64))
        np.testing.assert_array_equal(s, np.arange(65) - step)
        np.testing.assert_array_equal(n[:, 0], np.arange(64) + step)
        np.testing.assert_array_equal(again, v)
        assert not np.shares_memory(again, v)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_full_selection_and_mixed_fallback():
    arr = ti.ndarray(ti.i32, shape=4)
    field = ti.field(ti.i32, shape=4, offset=-1)
    other = ti.field(ti.f32, shape=4)
    reference = np.arange(4, dtype=np.int32)
    arr.from_numpy(reference)
    field.from_numpy(reference)
    other.fill(1.5)
    with ti.interop.prepare_readback([(arr, slice(None)), (arr, reference.astype(np.uint32))]) as stream:
        assert not stream._gathers
        assert not stream._cpu_rows
        assert stream.submit()
        ti.sync()
        for value in stream.poll().values:
            np.testing.assert_array_equal(value, reference)
    with ti.interop.prepare_readback([(field, reference), (arr, [0, 2, 1, 3]), other]) as stream:
        assert stream.submit()
        ti.sync()
        a, b, c = stream.poll().values
        np.testing.assert_array_equal(a, reference)
        np.testing.assert_array_equal(b, [0, 2, 1, 3])
        np.testing.assert_array_equal(c, np.full(4, 1.5))


@test_utils.test(arch=ti.cpu)
def test_preparation_error_keeps_previous_sample_and_allows_retry():
    source = ti.ndarray(ti.i32, shape=1)
    with ti.interop.prepare_readback([source], slots=1) as stream:
        assert stream.submit(before_capture=lambda: source.fill(8))

        def interrupted():
            source.fill(9)
            raise ValueError("interrupted")

        with pytest.raises(ValueError, match="interrupted"):
            stream.submit(before_capture=interrupted)
        with pytest.raises(RuntimeError, match="preparing"):
            stream.submit(before_capture=stream.submit)
        with pytest.raises(TypeError, match="callable"):
            stream.submit(before_capture=42)
        assert stream.stats()["submitted"] == 1
        assert stream.poll().values[0].item() == 8
        assert stream.submit()
        assert stream.poll().values[0].item() == 9
        with pytest.raises(RuntimeError, match="closed"):
            stream.submit(before_capture=stream.close)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_contiguous_field_windows_share_a_packet():
    position = ti.Vector.field(2, ti.f32, shape=512)
    energy = ti.field(ti.f32, shape=500)
    rows = np.arange(512, dtype=np.float32)
    position.from_numpy(np.stack([rows, -rows], axis=1))
    energy.from_numpy(rows[:500])
    sources = [(position, slice(90, 218)), (energy, slice(-140, -10)), (position, slice(0, 128))]
    with ti.interop.prepare_readback(sources, delivery="ordered") as stream:
        assert len(stream._gathers) == len(stream._arrays) == 1
        assert stream.stats()["packet_bytes"] == (128 * 4 + 130) * 4
        assert stream.submit()
        energy.fill(0)
        assert stream.submit()
        x, e, y = stream.wait_next().values
        np.testing.assert_array_equal(x[:, 1], -rows[90:218])
        np.testing.assert_array_equal(e, rows[360:490])
        np.testing.assert_array_equal(y[:, 0], rows[:128])
        np.testing.assert_array_equal(stream.wait_next().values[1], np.zeros(130))

    # Unbalanced windows retain the general gather in the requested order.
    strided = [*sources[:2], (position, slice(8, 1, -2))]
    with ti.interop.prepare_readback(strided, delivery="ordered") as stream:
        assert stream.submit()
        np.testing.assert_array_equal(stream.wait_next().values[2][:, 0], [8, 6, 4, 2])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False)
def test_field_packet_shared_indices_and_reversed_slices():
    f = ti.field(ti.i32, shape=32)
    g = ti.Vector.field(2, ti.i32, shape=32)
    data = np.arange(32, dtype=np.int32)
    f.from_numpy(data)
    g.from_numpy(np.stack((data, -data), axis=1))
    rows = np.array([31, 5, 5, 3, 17], np.int32)
    for selection in (rows, slice(31, 3, -3), slice(0, 32, 3)):
        expected = data[selection].copy()
        sources = [(f, selection), (g, selection), (f, selection)]
        with ti.interop.prepare_readback(sources, delivery="ordered") as stream:
            assert len(stream._gathers) == 1
            rows[:] = 0
            assert stream.submit()
            a, b, c = stream.wait_next().values
            np.testing.assert_array_equal(a, expected)
            np.testing.assert_array_equal(b[:, 1], -expected)
            np.testing.assert_array_equal(c, expected)
    with pytest.raises(ValueError, match="outside"):
        ti.interop.prepare_readback([(f, [32])] * 3)
    with ti.interop.prepare_readback([(f, [1]), (g, [3]), (f, [2])], delivery="ordered") as stream:
        stream.submit()
        a, b, c = stream.wait_next().values
        assert (a[0], b[0, 1], c[0]) == (1, -3, 2)
