"""CUDA ranges protected for deferred reads and autograd. No eager Torch import."""

from bisect import bisect_left, bisect_right, insort
from contextlib import contextmanager
from threading import RLock, get_ident, local
from weakref import WeakKeyDictionary, WeakSet, finalize

from taichi_forge._lib import core as _ti_core


# Only integer intervals, never a strong reference back into the graph.
# A pack can outlive the hook scope, be unpacked more than once, or be
# discarded without any unpack. Only destruction ends that particular loan.
class _Intervals:
    """Multiset of nonempty half-open ranges, including identical saves."""

    def __init__(self):
        self._starts = []
        self._ends = []
        self._lock = RLock()

    def __len__(self):
        return len(self._starts)

    def add(self, owner, lo, hi):
        self.acquire(lo, hi)
        finalize(owner, self.release, lo, hi)

    def acquire(self, lo, hi):
        with self._lock:
            insort(self._starts, lo)
            insort(self._ends, hi)

    def release(self, lo, hi):
        with self._lock:
            self._starts.pop(bisect_left(self._starts, lo))
            self._ends.pop(bisect_left(self._ends, hi))

    def overlaps(self, lo, hi):
        # Subtract saves already ended at lo from those started before hi.
        # Neither a long tape nor nested views require scanning every save.
        with self._lock:
            return lo < hi and bisect_left(self._starts, hi) > bisect_right(self._ends, lo)


_live = _Intervals()
# Every active write is also in _live so existing fast paths keep a
# single admission test. Even a proven reader must avoid these bytes.
_external_writes = _Intervals()


@contextmanager
def external_access(reads, writes):
    """Reserve declared ranges through the return edge, including on error."""
    sources = tuple(span(value) for value in reads)
    targets = tuple(span(value) for value in writes)
    if _live:
        for bounds in sources:
            check(bounds, reader=True)
        for bounds in targets:
            check(bounds)
    # Validate the whole submission before exposing any reservation.
    for bounds in sources + targets:
        _live.acquire(*bounds)
    for bounds in targets:
        _external_writes.acquire(*bounds)
    try:
        yield
    finally:
        for bounds in targets:
            _external_writes.release(*bounds)
        for bounds in sources + targets:
            _live.release(*bounds)


def span(tensor):
    if not tensor.numel():
        return (0, 0)
    start = tensor.data_ptr()
    if tensor.is_contiguous():
        return start, start + tensor.nbytes
    # Holes are protected too. numel alone misses e.g. the tail of x[::2].
    last = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    return start, start + (last + 1) * tensor.element_size()


def _overlaps(bounds, intervals):
    lo, hi = bounds
    return lo < hi and any(lo < end and start < hi for start, end in intervals)


# Cache identities of compiled specializations, never user buffers or pointers.
_writes = WeakKeyDictionary()


def _write_slots(prog, kernel):
    summary = prog._kernel_resource_effects(kernel)
    if not summary.get("available"):
        return None
    if not summary.get("opaque", True):
        return frozenset(
            tuple(effect["arg_id"])
            for effect in summary["effects"]
            if effect["resource_kind"] == "argument" and effect["access"] != "read"
        )
    # A block collective alone can prevent scheduling analysis. Require
    # independent proof before admitting even a reported read in opaque IR.
    query = getattr(_ti_core, "_torch_cuda_collective_write_slots", None)
    if query is not None and set(summary["side_effects"]) <= {"opaque", "atomic"}:
        slots = query(prog, kernel)
        if slots is not None:
            return frozenset((index,) for index in slots)
    return None


def read_only(prog, kernel, slot):
    if kernel not in _writes:
        _writes[kernel] = _write_slots(prog, kernel)
    slots = _writes[kernel]
    return slots is not None and slot not in slots


def check(bounds, prog=None, kernel=None, slot=None, *, reader=False):
    if _live.overlaps(*bounds):
        if _external_writes and _external_writes.overlaps(*bounds):
            raise RuntimeError("CUDA access overlaps an active external write. Finish its handoff first.")
        if reader or (kernel is not None and read_only(prog, kernel, slot)):
            return
        raise RuntimeError(
            "Possible write to a CUDA value saved for backward or reserved for a deferred read or external access. "
            "Use a disjoint output, finish the read or backward first, or explicitly snapshot during forward."
        )


def check_array(array, kernel=None, slot=None, *, reader=False):
    if _live:
        base = getattr(array, "_torch_cuda_export", None)
        if base is not None:
            check(span(base), array._runtime_prog, kernel, slot, reader=reader)


def check_view(view, prog, kernel=None, slot=None, *, reader=False):
    # A view can project another view. Reachability is relative to the
    # original allocation, including the producer offset exactly once.
    source = view._source
    while getattr(source, "_is_dense_ndarray_view", False):
        source = source._source
    if isinstance(source, _ti_core._ExternalDenseStorage):
        if prog.config().arch != _ti_core.Arch.cuda:
            return
        if source.provider != "dlpack":
            if _external_writes:
                raise RuntimeError("Cannot exclude aliasing with an active external write")
            if not reader and (kernel is None or not read_only(prog, kernel, slot)):
                raise RuntimeError("Cannot exclude aliasing with CUDA values saved for backward")
            return
        imported_base = getattr(source, "_cuda_dlpack_base", None)
        if imported_base is None:
            raise RuntimeError("Rebuild the Forge extension to check saved CUDA values against DLPack imports")
        base = imported_base()
    else:
        tensor = getattr(source, "_torch_cuda_export", None)
        if tensor is None:
            return
        base = tensor.data_ptr()
    props = view.descriptor.properties
    check((base + props["reachable_begin"], base + props["reachable_end"]), prog, kernel, slot, reader=reader)


class _Packed:
    def __init__(self, tensor, bounds):
        self.tensor = tensor
        # Torch skips its normal version check for saved_tensors_hooks,
        # even for saves we did not copy (including CPU intermediates).
        self.version = tensor._version
        if bounds[0] < bounds[1]:
            _live.add(self, *bounds)

    def unpack(self):
        if self.tensor._version != self.version:
            raise RuntimeError("Torch tensor saved for backward changed version after the forward pass")
        return self.tensor.detach()


# Mirror the thread-local lifetime of Torch save hooks. Collect actual
# packs rather than child scopes, which may start earlier or end later.
_collectors = local()


@contextmanager
def collect(device, stream, targets=()):
    group = SavedValues(device, targets)
    group._owner = (get_ident(), stream)
    previous = getattr(_collectors, "stack", ())
    _collectors.stack = (*previous, group)
    try:
        yield group
    finally:
        _collectors.stack = previous


class SavedValues:
    """Cumulative logical counts for one forward scope, not allocator totals."""

    def __init__(self, device, targets):
        self._device = device
        self._targets = targets
        self._pending = WeakSet()
        self._owner = None
        self.saved_count = 0
        self.snapshot_count = 0
        self.snapshot_bytes = 0

    def _check_group(self):
        if self._owner is None:
            return
        import torch

        if not self.saved_count:
            raise RuntimeError("No CUDA saves collected from torch_cuda_saved_values")
        if self._owner != (get_ident(), torch.cuda.current_stream(self._device).cuda_stream):
            raise RuntimeError("Consume the saved group on the collecting thread and CUDA stream")

    @contextmanager
    def consume(self, *, pipeline=None, reads=(), also=(), writes=()):
        """Order a backward pass on the current stream with Forge.

        Pin surviving storage through the return edge, even if backward
        drops the final graph reference before device reads finish.
        For a joint backward on the same stream, pass other forward
        scopes in also. Their live saves join the same read stage without
        merging their lifetimes or changing their snapshot policies.
        Include late inputs such as cotangents in reads for one handoff.
        These are read only during this stage and never snapshotted.

        Declare existing, disjoint gradient buffers in writes before entry.
        With writes, yield their resolved tensors in order. For fresh results
        used later within a pipeline, call pipeline.publish inside this scope.
        """
        from taichi_forge.interop._torch_cuda import _backward_access, torch_cuda_access

        if not isinstance(reads, (tuple, list)):
            raise TypeError("Pass reads as a sequence (tuple or list), even for one input")

        if not isinstance(writes, (tuple, list)):
            raise TypeError("Pass writes as a sequence (tuple or list), even for one output")

        # Hold the interval registrations as well as the storage. Autograd
        # can release a pack before a reentrant writer sees the return event.
        if not isinstance(also, (tuple, list)):
            raise TypeError("Pass also as a tuple or list of saved-value scopes")
        self._check_group()
        if also:
            for scope in also:
                if not isinstance(scope, SavedValues):
                    raise TypeError("Expected saved-value scopes in also")
                if scope._device != self._device:
                    raise ValueError("Joint backward requires saved values on the same CUDA device")
                scope._check_group()
            # A group and its children can refer to the same pack. Deduplicate
            # by object identity, never by address or tensor equality.
            pending = tuple(dict.fromkeys(pack for scope in (self, *also) for pack in scope._pending))
        else:
            pending = tuple(self._pending)
        borrowed = []
        try:
            tensors = tuple(entry.tensor for entry in pending) + tuple(reads)
            if writes:
                # The declared handoff guards both late reads and writes
                # through the return event, including on partial failure.
                with _backward_access(tensors, tuple(writes), pipeline) as targets:
                    yield targets
                return
            if pipeline is None:
                handoff = torch_cuda_access(*tensors)
            else:
                # Without explicit writes only fresh outputs are allowed.
                handoff = pipeline.access(reads=tensors)
            with handoff as resolved:
                if reads:
                    # Only the late inputs need temporary guards. The forward
                    # packs may remain live across multiple backward calls.
                    values = tensors if resolved is None else resolved
                    for tensor in values[len(pending) :]:
                        lo, hi = span(tensor)
                        if lo < hi:
                            _live.acquire(lo, hi)
                            borrowed.append((lo, hi))
                yield
        finally:
            for bounds in borrowed:
                _live.release(*bounds)
            # An exception traceback may retain this frame.
            del pending

    def _pack(self, value):
        import torch

        if value.layout != torch.strided or value.is_nested:
            raise TypeError("Expected dense strided Torch values saved for backward")
        tensor = value.detach()
        if not tensor.is_cuda:
            return _Packed(tensor, (0, 0))
        if tensor.device != self._device or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Saved CUDA values require the same device and no graph capture")
        bounds = span(tensor)
        copied = _overlaps(bounds, self._targets)
        groups = getattr(_collectors, "stack", ())
        if groups:
            owner = (get_ident(), torch.cuda.current_stream(self._device).cuda_stream)
            for group in groups:
                if group._device != self._device or group._owner != owner:
                    raise RuntimeError("Collect protected forwards on the same device and CUDA stream")
                # Torch invokes only the innermost hook. Combine the active
                # selectors on the original range before making any copy.
                if not copied and group is not self and group._targets:
                    copied = _overlaps(bounds, group._targets)
        if copied:
            tensor = tensor.clone()
            bounds = span(tensor)
        packed = _Packed(tensor, bounds)
        self._remember(packed, bounds, copied)
        for group in groups:
            if group is not self:
                group._remember(packed, bounds, copied)
        return packed

    def _remember(self, packed, bounds, copied):
        self.saved_count += 1
        if copied:
            self.snapshot_count += 1
            self.snapshot_bytes += packed.tensor.nbytes
        if bounds[0] < bounds[1]:
            self._pending.add(packed)
