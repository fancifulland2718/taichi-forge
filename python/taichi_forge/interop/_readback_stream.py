"""Bounded host snapshots on the ordinary Program queue."""

from collections import deque
from typing import NamedTuple

import numpy as np

from taichi_forge._lib import core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.matrix import MatrixField, MatrixNdarray, VectorNdarray
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types.primitive_types import i32, u8

from ._readback import _layout


class ReadbackSnapshot(NamedTuple):
    """One independently owned sample. Index starts at one and includes latest-only skips."""

    index: int
    values: tuple


def _field_batch(specs):
    """Gather balanced Field columns with fixed slices or one shared row selection."""
    if not 3 <= len(specs) <= 8:
        return None
    columns = tuple(s if isinstance(s, tuple) else (s, None) for s in specs)
    if not all(len(s) == 2 and isinstance(s[0], (ScalarField, MatrixField)) for s in columns):
        return None
    selection = None
    indexed = [rows for _, rows in columns if rows is not None and not isinstance(rows, slice)]
    if indexed:
        if len(indexed) != len(columns):
            return None
        selection = np.asarray(indexed[0])
        if selection.ndim != 1 or not selection.size or selection.dtype.kind not in "iu":
            return None
        low, high = int(selection.min()), int(selection.max())
        if low < 0 or high >= 2**31:
            return None
        for rows in indexed[1:]:
            if rows is not indexed[0]:
                other = np.asarray(rows)
                if other.dtype.kind not in "iu" or not np.array_equal(other, selection):
                    return None
    fields = tuple(field for field, _ in columns)
    for field in fields:
        field._check_runtime()
    impl.get_runtime().materialize()
    dtype = fields[0].dtype
    scalar = np.dtype(to_numpy_type(dtype))
    spans = []
    layouts = []
    total = 0
    for field, rows in columns:
        if field.dtype != dtype or len(field.shape) != 1 or any(field.snode.ptr.offset):
            return None
        if isinstance(field, MatrixField):
            if field.ndim != 1 or field.n > 4:
                return None
            width = field.n
        else:
            width = 0
        start, step, length = 0, 1, field.shape[0]
        if selection is not None:
            if high >= length:
                return None  # General path produces the usual bounds error.
            length = len(selection)
        elif rows is not None:
            start, end, step = rows.indices(length)
            if length > 2**31 - 1:
                return None
            length = len(range(start, end, step))
            if not length:
                return None
            if length == 1:
                step = 1
        shape = (length, width) if width else (length,)
        layouts.append((shape, scalar, total * scalar.itemsize))
        spans.append((length, width, total, start, step))
        total += length * max(width, 1)
    extent = max(span[0] for span in spans)
    if extent > 2 * min(span[0] for span in spans) or not 0 < total * scalar.itemsize <= 0x7fffffff:
        return None

    from taichi_forge._kernels import snapshot_field_batch, snapshot_indexed_field_batch

    output = ScalarNdarray._private_scratch_storage(dtype, (total,))
    spans = tuple(spans)
    serial = impl.current_cfg().arch in (core.Arch.x64, core.Arch.arm64) and extent <= 256
    if selection is not None:
        indices = impl.ndarray(i32, shape=(extent,))
        indices.from_numpy(np.ascontiguousarray(selection, dtype=np.int32))
        return output, lambda: snapshot_indexed_field_batch(fields, spans, indices, output, serial), layouts
    return output, lambda: snapshot_field_batch(fields, spans, extent, output, serial), layouts


def _source(spec, position, cpu_rows):
    """Prepare an optional projection. Its scratch is ordered before every D2H."""
    from taichi_forge import _kernels
    from taichi_forge.lang._field_coordinates import element_type

    source, rows = spec if isinstance(spec, tuple) else (spec, None)
    field = isinstance(source, (ScalarField, MatrixField))
    if not field and not isinstance(source, (ScalarNdarray, VectorNdarray, MatrixNdarray)):
        raise TypeError("Expected a scalar, vector or matrix ndarray or Field")
    source._check_runtime()
    if not field and rows is None:
        return source, None

    if field:
        impl.get_runtime().materialize()
    shape = tuple(source.shape)
    offsets = tuple(source.snode.ptr.offset) if field else ()
    cpu = impl.current_cfg().arch in (core.Arch.x64, core.Arch.arm64)

    def complete():
        if not field:
            return source, None
        output = impl.ndarray(element_type(source), shape=shape)
        if cpu and len(shape) == 1 and shape[0] <= 256:
            # A short identity selection must not turn a serial gather into
            # a parallel loop just because its index buffer was eliminated.
            offset = offsets[0] if offsets else 0
            return output, lambda: _kernels.snapshot_short_field(source, offset, output)
        return output, lambda: _kernels.snapshot_field(source, output, offsets)

    if rows is None:
        return complete()
    if len(shape) != 1:
        raise ValueError("Readback row selection requires a 1-D source")
    if isinstance(rows, slice):
        bounds = rows.indices(shape[0])
        if shape[0] and bounds == (0, shape[0], 1):
            return complete()
        rows = np.arange(*bounds, dtype=np.int64)
    else:
        rows = np.asarray(rows)
    if rows.ndim != 1 or not rows.size or rows.dtype.kind not in "iu":
        raise ValueError("Expected nonempty 1-D integer row indices")
    low, high = int(rows.min()), int(rows.max())
    if low < 0 or high >= shape[0]:
        raise ValueError("Readback row outside source extent")
    offset = offsets[0] if offsets else 0
    if high + offset > 2**31 - 1 or low + offset < -(2**31):
        raise ValueError("Readback row must fit signed i32")
    if len(rows) == shape[0] and low == 0 and high == len(rows) - 1:
        if np.array_equal(rows, np.arange(len(rows), dtype=np.int64)):
            return complete()
    if cpu and not field:
        dtype = np.dtype(to_numpy_type(source.dtype))
        full_shape = shape + tuple(source.element_shape)
        # For small CPU columns a bulk read into reusable scratch and a
        # NumPy gather cost less than dispatching a kernel per column.
        if int(np.prod(full_shape)) * dtype.itemsize <= 256 * 1024:
            cpu_rows[position] = (np.empty(full_shape, dtype=dtype), rows.astype(np.intp, copy=True))
            return source, None
    if isinstance(source, VectorNdarray):
        output = VectorNdarray(source.n, source.dtype, (len(rows),))
    elif isinstance(source, MatrixNdarray):
        output = MatrixNdarray(source.n, source.m, source.dtype, (len(rows),))
    else:
        output = impl.ndarray(element_type(source) if field else source.dtype, shape=(len(rows),))
    indices = impl.ndarray(i32, shape=(len(rows),))
    indices.from_numpy(np.ascontiguousarray(rows.astype(np.int64) + offset, dtype=np.int32))
    gather = _kernels.snapshot_field_rows if field else _kernels.snapshot_array_rows
    # Launching a CPU worker pool dominates a small diagnostic gather.
    serial = cpu and len(rows) <= 256
    return output, lambda: gather(source, indices, output, serial)


def prepare_readback(sources, *, slots=3, delivery="latest"):
    """Prepare snapshots of ndarrays, Fields or (source, rows) pairs.

    Allocate 1 to 256 slots (default 3). Rows are fixed zero-based 1-D
    positions or a slice. Submit on the producer thread. The default "latest"
    allows skips. With "ordered", consume each sample in order and handle
    BufferError before advancing the producer.
    """
    runtime = impl.get_runtime()
    with runtime._graph_execution_runtime_lock:
        if runtime.prog is None:
            raise RuntimeError("prepare_readback requires ti.init()")
        return _ReadbackStream(runtime, sources, slots, delivery)


class _ReadbackStream:
    def __init__(self, runtime, sources, slots, delivery):
        if delivery not in ("latest", "ordered"):
            raise ValueError('delivery must be "latest" or "ordered"')
        self._ordered = delivery == "ordered"
        if isinstance(slots, bool) or not isinstance(slots, (int, np.integer)) or not 1 <= slots <= 256:
            raise ValueError("slots must be an integer between 1 and 256")
        self._lock = runtime._graph_execution_runtime_lock
        self._prog = runtime.prog
        self._arch = impl.current_cfg().arch
        self._pending = deque()
        self._free = []
        self._attempts = self._skipped = self._delivered = 0
        self._failed = False
        self._closed = True
        self._cpu_rows = {}
        self._preparing = False
        sources = tuple(sources)
        batch = _field_batch(sources)
        if batch is not None:
            prepared = (batch[:2],)
        else:
            prepared = tuple(_source(spec, i, self._cpu_rows) for i, spec in enumerate(sources))
        self._sources = tuple(src for src, _ in prepared)
        self._gathers = tuple(fn for _, fn in prepared if fn is not None)
        self._arrays = tuple(src.arr for src in self._sources)
        counts = {i: len(rows) for i, (_, rows) in self._cpu_rows.items()}
        self._layouts, self._size = _layout(self._sources, self._prog, counts)
        self._spans = tuple(slice(start, start + int(np.prod(shape)) * dtype.itemsize)
                            for shape, dtype, start in self._layouts)
        if batch is not None:
            # The transfer uses one physical span. The consumer sees the
            # original per-field shapes and offsets within that span.
            self._layouts = batch[2]
        self._closed = False
        try:
            for _ in range(slots):
                if self._arch == core.Arch.cuda:
                    slot = self._prog._create_cuda_graph_observation_readback(self._size)
                elif self._arch == core.Arch.vulkan:
                    slot = ScalarNdarray._graph_observation_storage(u8, (self._size,))
                elif self._arch in (core.Arch.x64, core.Arch.arm64):
                    slot = np.empty(self._size, dtype=np.uint8)
                else:
                    raise RuntimeError("prepare_readback requires CPU, CUDA or Vulkan")
                self._free.append(slot)
        except BaseException:
            self.close()
            raise

    def _check(self):
        if self._closed or self._failed or impl.get_runtime().prog is not self._prog:
            raise RuntimeError("Readback stream closed, failed or runtime reset")

    def _enqueue(self, slot):
        for gather in self._gathers:
            gather()
        if self._arch == core.Arch.cuda:
            self._prog._enqueue_cuda_graph_observation_readback(slot, self._arrays)
            return self._prog._record_runtime_completion()
        if self._arch == core.Arch.vulkan:
            return self._prog._submit_vulkan_readback(self._arrays, slot.arr)
        view = memoryview(slot)
        destinations = [view[span] for span in self._spans]
        for i, (scratch, _) in self._cpu_rows.items():
            destinations[i] = scratch
        self._prog.copy_ndarrays_to_host(self._arrays, destinations)
        for i, (scratch, rows) in self._cpu_rows.items():
            shape, dtype, start = self._layouts[i]
            out = np.ndarray(shape, dtype=dtype, buffer=slot, offset=start)
            # Rows were checked and copied at preparation. Avoid NumPy's
            # buffered output path for mode="raise".
            np.take(scratch, rows, axis=0, out=out, mode="clip")
        return None

    def submit(self, *, before_capture=None):
        """Offer one sample without waiting for storage or a reader.

        An optional zero-argument callback may prepare diagnostic fields.
        It runs on the producer only after admission, never on a skipped
        offer. Keep required work, errors and state changes outside it.
        A full ordered stream raises BufferError before admission. Consume
        the oldest sample and retry with the same source state.
        """
        if before_capture is not None and not callable(before_capture):
            raise TypeError("before_capture must be callable")
        with self._lock:
            self._check()
            if self._preparing:
                raise RuntimeError("Cannot submit while preparing a readback")
            if not self._free:
                if self._ordered:
                    raise BufferError("Ordered readback full. Consume a snapshot and retry the same step.")
                # On one ordered queue, leave a ready sample for submit-then-poll.
                completion = self._pending[1 if len(self._pending) > 1 else 0][2]
                if completion is not None and not completion.done():
                    self._attempts += 1
                    self._skipped += 1
                    return False
            if before_capture is None:
                return self._capture()
            self._preparing = True

        # Do not call user code under the runtime lock. A poll can only
        # free more slots. Keep the previous sample if preparation fails.
        try:
            before_capture()
            with self._lock:
                self._check()
                return self._capture()
        finally:
            with self._lock:
                self._preparing = False

    def _capture(self):
        slot = self._free.pop() if self._free else self._pending.popleft()[1]
        try:
            completion = self._enqueue(slot)
        except BaseException:
            # A prefix may already be in flight without a completion.
            self._failed = True
            self._free.append(slot)
            raise
        self._attempts += 1
        self._pending.append((self._attempts, slot, completion))
        return True

    def poll(self):
        """Take the oldest ordered or newest latest snapshot if ready, without waiting."""
        return self._take(wait=False)

    def wait_next(self):
        """Wait for just the oldest ordered snapshot. Return None if the queue is empty."""
        if not self._ordered:
            raise RuntimeError("wait_next requires ordered delivery")
        return self._take(wait=True)

    def _take(self, *, wait):
        with self._lock:
            self._check()
            candidates = self._pending if self._ordered else reversed(self._pending)
            for index, slot, completion in candidates:
                if completion is not None:
                    if wait:
                        completion.wait()
                    elif not completion.done():
                        if self._ordered:
                            return None
                        continue
                fresh = np.empty(self._size, dtype=np.uint8)
                host = fresh
                if self._arch == core.Arch.cuda:
                    self._prog._copy_cuda_graph_observation_readback_to_host(slot, (host,))
                elif self._arch == core.Arch.vulkan:
                    self._prog._copy_host_readable_graph_observations_to_host([slot.arr], [host])
                else:
                    # Hand the CPU storage to the reader without a second copy.
                    host = slot
                values = tuple(np.ndarray(shape, dtype=dtype, buffer=host, offset=start)
                               for shape, dtype, start in self._layouts)
                while self._pending and self._pending[0][0] <= index:
                    retired = self._pending.popleft()[1]
                    self._free.append(fresh if retired is host else retired)
                self._delivered += 1
                return ReadbackSnapshot(index, values)
            return None

    def stats(self):
        with self._lock:
            pending = len(self._pending)
            retired = self._attempts - self._skipped - self._delivered - pending
            counts = dict(submitted=self._attempts, skipped=self._skipped, delivered=self._delivered,
                          superseded=retired, pending=pending, packet_bytes=self._size)
            if self._ordered:
                counts.update(superseded=0, discarded=retired)
            return counts

    def close(self, *, discard=False):
        """Retire copies. Drain ordered results first or explicitly discard them."""
        with self._lock:
            if self._closed:
                return
            if self._ordered and self._pending and not discard and not self._failed:
                if self._prog is impl.get_runtime().prog:
                    raise BufferError("Unread ordered snapshots. Drain with wait_next() or close(discard=True).")
            self._closed = True
            if self._prog is impl.get_runtime().prog:
                if self._failed:
                    impl.get_runtime().sync()
                for _, slot, completion in self._pending:
                    if completion is not None:
                        completion.wait()
                    self._free.append(slot)
                if self._arch == core.Arch.cuda:
                    for slot in self._free:
                        self._prog._destroy_cuda_graph_observation_readback(slot)
            self._pending.clear()
            self._free.clear()
            self._cpu_rows.clear()
            self._sources = self._arrays = self._gathers = ()
            self._prog = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, exc_type, *_):
        self.close(discard=exc_type is not None)

    def __del__(self):
        if not getattr(self, "_closed", True):
            try:
                self.close(discard=True)
            except Exception:
                # Failed completions must not recycle pinned storage.
                # The Program owns remaining allocations until reset.
                pass
