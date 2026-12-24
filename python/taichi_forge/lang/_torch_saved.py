"""CUDA ranges protected for deferred reads and autograd. No eager Torch import."""

from bisect import bisect_left, bisect_right, insort
from contextlib import contextmanager, nullcontext
from threading import RLock, get_ident, local
from weakref import WeakKeyDictionary, WeakSet, finalize, ref

from taichi_forge._lib import core as _ti_core


# Only integer intervals, never a strong reference back into the graph.
# A pack can outlive the hook scope, be unpacked more than once, or be
# discarded without any unpack. A loan ends on destruction or after the
# pack has been explicitly redirected to an ordered snapshot.
class _Intervals:
    """Multiset of nonempty half-open ranges, including identical saves."""

    def __init__(self):
        self._starts = []
        self._ends = []
        # A release cannot invalidate a prior admission. A new reservation
        # can, even if another one was released and the count did not grow.
        self.acquisitions = 0
        self._lock = RLock()

    def __len__(self):
        return len(self._starts)

    def add(self, owner, lo, hi):
        self.acquire(lo, hi)
        try:
            return finalize(owner, self.release, lo, hi)
        except BaseException:
            self.release(lo, hi)
            raise

    def acquire(self, lo, hi):
        with self._lock:
            insort(self._starts, lo)
            insort(self._ends, hi)
            self.acquisitions += 1

    def release(self, lo, hi):
        with self._lock:
            self._starts.pop(bisect_left(self._starts, lo))
            self._ends.pop(bisect_left(self._ends, hi))

    def count_overlaps(self, lo, hi):
        # Subtract saves already ended at lo from those started before hi.
        with self._lock:
            return bisect_left(self._starts, hi) - bisect_right(self._ends, lo) if lo < hi else 0

    def overlaps(self, lo, hi):
        return self.count_overlaps(lo, hi) > 0


_live = _Intervals()
# Every active write is also in _live so existing fast paths keep a
# single admission test. Even a proven reader must avoid these bytes.
_external_writes = _Intervals()


def external_access(reads, writes):
    """Reserve declared ranges through the return edge, including on error."""
    sources = tuple(span(value) for value in reads)
    targets = tuple(span(value) for value in writes)
    return reserve_ranges(sources, targets)


@contextmanager
def reserve_ranges(sources, targets, *, publication=None):
    """Hold resolved byte ranges for one stage, including its return edge."""
    if _live:
        for bounds in sources:
            check(bounds, reader=True)
        if publication is None:
            for bounds in targets:
                check(bounds)
        else:
            # Only an already submitted worker result may coincide with
            # its own saves. Independent reservations still block publication.
            for bounds, matches in zip(targets, publication, strict=True):
                if _live.count_overlaps(*bounds) != sum(release.alive for release in matches):
                    check(bounds)
    # Validate the whole submission before exposing any reservation.
    for bounds in sources + targets:
        _live.acquire(*bounds)
    for bounds in targets:
        _external_writes.acquire(*bounds)
    try:
        # A worker can reuse the actual read spans for a later handoff.
        yield sources
    finally:
        for bounds in targets:
            _external_writes.release(*bounds)
        for bounds in sources + targets:
            _live.release(*bounds)


def _save_range(owner, tensor, bounds):
    release = _live.add(owner, *bounds)
    # A worker may return an activation saved by a nested module. Keep
    # only weak provenance. Neither the graph nor its loans belong to us.
    for stage in getattr(_collectors, "reads", ()):
        if stage.output_saves is not None:
            stage.output_saves.append((bounds, ref(tensor), release))
    return release


def worker_publication(outputs, saves):
    """Fence fresh results already saved by the operation that produced them."""
    if not saves:
        return external_access((), outputs)
    targets = tuple(span(t) for t in outputs)
    # Resolve all storage identities before validating any target. A later
    # tensor callback can reenter and reserve an earlier output. Keep the
    # actual finalizers so an expired save cannot stand in for another loan.
    publication = []
    for output, bounds in zip(outputs, targets):
        matches = []
        publication.append(matches)
        if not _live.overlaps(*bounds):
            continue
        storage = output.untyped_storage()
        for (lo, hi), value, release in saves:
            if lo < bounds[1] and bounds[0] < hi:
                saved = value()
                if saved is not None and saved.untyped_storage() is storage:
                    matches.append(release)
    return reserve_ranges((), targets, publication=publication)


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
    # Effects use argument paths. A bare integer never matches a tuple
    # in the write set, even when it identifies the very same argument.
    if not isinstance(slot, tuple) or not slot:
        return False
    if kernel not in _writes:
        _writes[kernel] = _write_slots(prog, kernel)
    slots = _writes[kernel]
    return slots is not None and slot not in slots


class ReservedWriteError(RuntimeError):
    """A possible write needs proof that this argument is read-only."""


def check(bounds, prog=None, kernel=None, slot=None, *, reader=False):
    if _live.overlaps(*bounds):
        if _external_writes and _external_writes.overlaps(*bounds):
            raise RuntimeError("CUDA access overlaps an active external write. Finish its handoff first.")
        if reader or (kernel is not None and read_only(prog, kernel, slot)):
            return
        raise ReservedWriteError(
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


class _Workspace:
    """Detached operands shared by all live CUDA packs from a declared call."""

    def __init__(self, inputs, generation):
        self.generation = generation
        # A large group may have many earlier saves. Check only those
        # made during this declaration, without extending their lifetime.
        self.anchors = WeakSet()
        self.tensors = tuple(value.detach() for value in inputs)
        self.versions = tuple(t._version for t in self.tensors)
        for tensor in self.tensors:
            bounds = span(tensor)
            if bounds[0] < bounds[1]:
                _save_range(self, tensor, bounds)


def fixed_workspace(inputs, generation, device, stream):
    """Reserve aliases held by the CPU marker independently of CUDA saves."""
    groups = getattr(_collectors, "stack", ())
    # A custom backward can retain only a CPU marker. No CUDA pack
    # will check the stream of its independently held aliases.
    if groups:
        owner = (get_ident(), stream)
        for group in groups:
            group._check_forward(device, owner)
    for value in inputs:
        bounds = span(value)
        if _external_writes:
            check(bounds, reader=True)
        if any(_overlaps(bounds, group._targets) for group in groups):
            raise RuntimeError("A snapshot cannot redirect a fixed workspace input")
    workspace = _Workspace(inputs, generation)
    for group in groups:
        if group._fixed_reads is None:
            group._fixed_reads = WeakSet()
        group._fixed_reads.add(workspace)
    return workspace


def _workspace_error(workspaces):
    # Return the reason without raising here. A retained traceback must
    # not become another owner of the workspace's write exclusions.
    from taichi_forge.lang import impl

    generation = impl.runtime_generation()
    for workspace in workspaces:
        if generation != workspace.generation:
            return "Saved workspace belongs to a previous runtime"
        if any(t._version != version for t, version in zip(workspace.tensors, workspace.versions)):
            return "Torch workspace input changed version after declaration"
    return None


class _Packed:
    unpacked = False
    worker_save = False
    workspaces = ()
    read_versions = ()

    def __init__(self, tensor, bounds):
        self.tensor = tensor
        # Torch skips its normal version check for saved_tensors_hooks,
        # even for saves we did not copy (including CPU intermediates).
        self.version = tensor._version
        if bounds[0] < bounds[1]:
            self.release = _save_range(self, tensor, bounds)

    def snapshot_error(self):
        # Replacing a worker save on the caller would need another
        # dependency before the backward running on its original stream.
        if self.worker_save:
            return "Cannot redirect a worker save after forward. Select an explicit forward snapshot instead"
        if self.unpacked:
            return "Cannot snapshot a saved value after unpack"
        if self.tensor._version != self.version:
            return "Saved CUDA value changed version before snapshot"
        if any(t._version != version for t, version in self.read_versions):
            return "Declared CUDA input changed version before snapshot"
        return _workspace_error(self.workspaces) if self.workspaces else None

    def unpack(self):
        if self.workspaces:
            error = _workspace_error(self.workspaces)
            if error:
                del self
                raise RuntimeError(error)
        if self.read_versions and any(t._version != version for t, version in self.read_versions):
            del self
            raise RuntimeError("Declared CUDA input changed version after the forward pass")
        if self.tensor._version != self.version:
            del self
            raise RuntimeError("Torch tensor saved for backward changed version after the forward pass")
        self.unpacked = True
        return self.tensor.detach()


# Mirror the thread-local lifetime of Torch save hooks. Collect actual
# packs rather than child scopes, which may start earlier or end later.
_collectors = local()


class _ReadIndex:
    """Narrow an immutable batch of (reader, start, end) spans for repeated lookups."""

    def __init__(self, ranges):
        self.ranges = sorted(ranges, key=lambda entry: entry[1])
        self.starts = [start for _, start, _ in self.ranges]
        self.ends = []
        last = 0
        for _, _, end in self.ranges:
            # A long enclosing read can end after many later starts.
            last = max(last, end)
            self.ends.append(last)

    def candidates(self, lo, hi):
        first = bisect_right(self.ends, lo)
        stop = bisect_left(self.starts, hi)
        return self.ranges[first:stop]


class _ReadStage:
    """One nestable set of declared inputs, indexed only if a save needs it."""

    def __init__(self, tensors, *, shared=None, output_saves=None):
        self.output_saves = output_saves
        self.tensors = tensors
        self.shared = shared
        self.ranges = None
        self.index = None

    def candidates(self, lo, hi):
        if self.ranges is None:
            self.ranges = tuple((source, *span(source)) for source in self.tensors)
            return self.ranges
        if len(self.ranges) <= 16:
            return self.ranges
        if self.index is None:
            # Amortize sorting only when a large declaration saves again.
            self.index = _ReadIndex(self.ranges)
            self.ranges = self.index.ranges
        return self.index.candidates(lo, hi)

    def __enter__(self):
        self.previous = getattr(_collectors, "reads", ())
        _collectors.reads = (*self.previous, self)

    def __exit__(self, *exc):
        _collectors.reads = self.previous
        del self.previous, self.tensors, self.ranges, self.index


def _read_versions(value, bounds):
    # A DLPack round trip can give an actual save an independent version
    # counter. Watch the declared inputs as well as the saved wrapper. This
    # is a conservative conflict check, never a proof of view ownership.
    lo, hi = bounds
    owners = {}
    for stage in _collectors.reads:
        for source, start, end in stage.candidates(lo, hi):
            if source is value or lo >= end or start >= hi or source.device != value.device:
                continue
            if source.is_inference():
                raise ValueError("An input overlapping a CUDA save needs a version counter or an explicit snapshot")
            if id(source) not in owners:
                owners[id(source)] = (source.detach(), source._version)
    return tuple(owners.values())


@contextmanager
def collect(device, stream, targets=(), *, protect=False):
    from taichi_forge.lang import impl

    group = SavedValues(device, targets)
    group._generation = impl.runtime_generation()
    group._owner = (get_ident(), stream.cuda_stream)
    group._stream = stream
    group._protect = protect
    previous = getattr(_collectors, "stack", ())
    _collectors.stack = (*previous, group)
    try:
        yield group
    finally:
        _collectors.stack = previous


def _workspace_reads(pending):
    # Multiple saves can share a workspace. Include it once per handoff.
    workspaces = dict.fromkeys(w for pack in pending for w in pack.workspaces)
    error = _workspace_error(workspaces)
    if error:
        del workspaces, pending
        raise RuntimeError(error)
    return tuple(tensor for workspace in workspaces for tensor in workspace.tensors)


def _select_saves(groups, targets, device):
    from taichi_forge.lang import impl

    stages = getattr(_collectors, "reads", ())
    if (
        getattr(_collectors, "stack", ())
        or getattr(_collectors, "consuming", False)
        or any(stage.shared is None for stage in stages)
    ):
        raise RuntimeError("Snapshot saved values between stages, outside forward and backward")
    # An explicit multi-stage loan remains pinned through its return
    # event. Neither a requested write nor the full save selected by a
    # partial write may touch that loan. Ordinary stages still block all.
    shared = tuple(bounds for stage in stages for bounds in stage.shared)
    del stages
    if shared and any(_overlaps(bounds, targets) for bounds in shared):
        raise RuntimeError("Snapshot would overlap a read shared across stages")
    if not isinstance(groups, (tuple, list)):
        raise TypeError("Pass saved groups as a tuple or list")
    selected = {}
    pack = workspace = None
    try:
        for group in groups:
            if not isinstance(group, SavedValues) or group._owner is None:
                raise TypeError("Expected a collecting Torch CUDA saved group")
            if group._generation != impl.runtime_generation() or group._device != device:
                raise RuntimeError("Saved group belongs to another runtime or device")
            group._check_group()
            for workspace in group._fixed_reads or ():
                if any(_overlaps(span(t), targets) for t in workspace.tensors):
                    raise RuntimeError("A late snapshot cannot redirect a fixed workspace input")
            for pack in group._pending:
                if pack in selected:
                    continue
                for workspace in pack.workspaces:
                    if any(_overlaps(span(t), targets) for t in workspace.tensors):
                        raise RuntimeError("A late snapshot cannot redirect a backward workspace")
                bounds = span(pack.tensor)
                if _overlaps(bounds, targets):
                    if shared and _overlaps(bounds, shared):
                        raise RuntimeError("Saved value overlaps a read shared across stages")
                    reason = pack.snapshot_error()
                    if reason:
                        raise RuntimeError(reason)
                    selected[pack] = pack.tensor
        return selected
    finally:
        # A retained validation error must not pin a still-valid prefix.
        del pack, workspace, selected


def _replace_saves(selected, copies):
    # Pin every replacement before releasing any original. An exception
    # before commit must leave both the graph and write exclusions intact.
    prepared = []
    pack = None
    try:
        try:
            for (pack, source), tensor in zip(selected.items(), copies, strict=True):
                reason = pack.snapshot_error()
                if reason or pack.tensor is not source:
                    raise RuntimeError(reason or "Saved value changed during snapshot")
                version = tensor._version
                release = _live.add(pack, *span(tensor))
                prepared.append((pack, tensor, version, release))
        except BaseException:
            for _, _, _, release in prepared:
                release()
            raise
        for pack, tensor, version, release in prepared:
            old = pack.release
            pack.tensor, pack.version, pack.release = tensor, version, release
            pack.read_versions = ()
            old()
    finally:
        del pack, prepared, selected


class SavedValues:
    """Cumulative logical counts for one forward scope, not allocator totals."""

    def __init__(self, device, targets):
        self._device = device
        self._targets = targets
        self._pending = WeakSet()
        self._owner = None
        self._protect = False
        self._workers_open = False
        self._worker_owner = None
        self.saved_count = 0
        self.snapshot_count = 0
        self.snapshot_bytes = 0
        self.workspace_snapshot_bytes = 0
        self._has_workspace = False
        self._fixed_reads = None

    def _check_forward(self, device, owner):
        if self._device != device or (self._worker_owner or self._owner) != owner:
            raise RuntimeError("Collect protected forwards on the same device and CUDA stream")

    def _check_workers(self, device, stream):
        from taichi_forge.lang import impl

        if (
            not self._protect
            or getattr(_collectors, "stack", ()) != (self,)
            or self._generation != impl.runtime_generation()
            or self._device != device
            or self._owner != (get_ident(), stream)
        ):
            raise RuntimeError("Use the sole active protected saved group on its collecting thread and stream")

    @contextmanager
    def _workers(self, device, stream):
        self._check_workers(device, stream)
        if self._workers_open:
            raise RuntimeError("Finish the previous workers before collecting more")
        self._workers_open = True
        try:
            yield
        finally:
            self._workers_open = False

    @contextmanager
    def _worker(self, stream):
        # Only change which forward stream the hooks accept. Backward and
        # snapshot selection still belong to the original collecting stream.
        self._worker_owner = (get_ident(), stream)
        try:
            yield
        finally:
            self._worker_owner = None

    @contextmanager
    def workspace(self, *inputs):
        """Prepare read-only Torch inputs retained separately by a custom backward.

        Enter inside a collecting group on its forward stream. Pass the yielded
        tuple to the operator, including every workspace reference. Active group
        snapshot selections apply before the call. Each selected input object
        is cloned once per declaration with its gradient connection intact.
        Provide ready inputs and stable bindings. This does not order streams.

        Each dependent backward must keep a nonempty CUDA save from this block
        alive until that backward. Use consume() for every backward. Work that
        outlives those saves needs independent protection and ordering.
        """
        import torch

        from taichi_forge.interop._torch_cuda import _streams
        from taichi_forge.lang import impl

        groups = getattr(_collectors, "stack", ())
        if self not in groups or impl.runtime_generation() != self._generation:
            raise RuntimeError("Declare workspace inputs inside their collecting group")
        _, device, stream, _ = _streams()
        owner = (get_ident(), stream.cuda_stream)
        if any((g._worker_owner or g._owner) != owner or g._device != device for g in groups):
            raise RuntimeError("Declare workspace inputs on the collecting thread and CUDA stream")
        if not inputs or not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise ValueError("Expected workspace inputs with gradient recording enabled")
        targets = tuple(bounds for group in groups for bounds in group._targets)
        unique = {}
        for value in inputs:
            if not isinstance(value, torch.Tensor) or value.device != device:
                raise TypeError(f"Expected workspace tensors on {device}")
            if value.layout != torch.strided or value.is_nested or value.is_inference():
                raise BufferError("Expected strided workspace tensors with version counters")
            bounds = span(value)
            if _external_writes:
                check(bounds, reader=True)
            unique[id(value)] = value, _overlaps(bounds, targets)

        prepared = {}
        for key, (value, copy) in unique.items():
            prepared[key] = value.clone() if copy else value
            if copy:
                for group in groups:
                    group.workspace_snapshot_bytes += value.nbytes

        workspace = _Workspace(prepared.values(), self._generation)
        previous = getattr(_collectors, "workspaces", ())
        _collectors.workspaces = (*previous, workspace)
        try:
            yield tuple(prepared[id(value)] for value in inputs)
            error = _workspace_error((workspace,))
            if error:
                raise RuntimeError(error)
            if not workspace.anchors:
                raise RuntimeError("Expected a live nonempty CUDA save for this workspace")
        finally:
            _collectors.workspaces = previous
            # An inner validation traceback must not keep the outer loans.
            del previous, workspace.anchors, workspace

    def _check_group(self):
        if self._owner is None:
            return
        import torch

        if self._workers_open:
            raise RuntimeError("Finish the workers before consuming their saved group")
        if not self.saved_count and not self._fixed_reads:
            raise RuntimeError("No CUDA saves collected from torch_cuda_saved_values")
        if self._owner != (get_ident(), torch.cuda.current_stream(self._device.index).cuda_stream):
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
        The guard covers allocator registration and both stream edges.
        Use a deferred read if protection must begin before this call.

        Declare existing, disjoint gradient buffers in writes before entry.
        With writes, yield their resolved tensors in order. For fresh results
        used later within a pipeline, call pipeline.publish inside this scope.
        """
        from taichi_forge.interop._torch_cuda import _backward_access, torch_cuda_access

        if not isinstance(reads, (tuple, list)):
            raise TypeError("Pass reads as a sequence (tuple or list), even for one input")

        if not isinstance(writes, (tuple, list)):
            raise TypeError("Pass writes as a sequence (tuple or list), even for one output")

        with self._backward_inputs(also) as tensors:
            saved_inputs = len(tensors)
            tensors += tuple(reads)
            if reads or writes:
                writes = tuple(writes)
                # Reserve late operands before even the first allocator
                # callback. The pinned packs already protect their inputs.
                with _backward_access(tensors, writes, pipeline, saved_inputs) as targets:
                    yield targets if writes else None
                return
            if pipeline is None:
                handoff = torch_cuda_access(*tensors)
            else:
                # Without explicit writes only fresh outputs are allowed.
                handoff = pipeline.access(reads=tensors)
            with handoff:
                yield

    def call_backward(self, operation, *reads, also=()):
        """Run a backward on the collecting stream and return fresh gradients here.

        Pass late read-only operands positionally. The callback receives
        resolved tensors and must return a fresh detached Torch CUDA tensor
        or a flat tuple of them with optional None entries. Keep all work
        on the collecting stream or join it there, including on error.
        Use consume() directly for pipelines, aliases or existing outputs.
        """
        import torch

        from taichi_forge.interop._torch_cuda import _call_backward, _streams
        from taichi_forge.lang import impl

        if not callable(operation):
            raise TypeError("Expected a callable backward operation")
        if self._owner is None or self._owner[0] != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("Use a saved group on its collecting thread and runtime")
        _, device, caller, _ = _streams()
        if device != self._device:
            raise RuntimeError("Use the collecting CUDA device")
        with torch.cuda.stream(self._stream) if caller != self._stream else nullcontext():
            with self._backward_inputs(also, dispatch=True) as saved:
                return _call_backward(operation, caller, saved, reads)

    @contextmanager
    def _backward_inputs(self, also, *, dispatch=False):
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
                if dispatch and (scope._owner is None or scope._generation != self._generation):
                    raise RuntimeError("Dispatch joint backward with saved groups from the same runtime")
                scope._check_group()
            # A group and its children can refer to the same pack. Deduplicate
            # by object identity, never by address or tensor equality.
            pending = tuple(dict.fromkeys(pack for scope in (self, *also) for pack in scope._pending))
        else:
            pending = tuple(self._pending)
        # Backward may release a CPU marker before the outer return edge.
        # Pin only the fixed reads, without delaying workspace recycling.
        fixed = ()
        if self._fixed_reads or also:
            fixed = tuple(w for scope in (self, *also) for w in scope._fixed_reads or ())
        previous = getattr(_collectors, "consuming", False)
        _collectors.consuming = True
        try:
            extra = ()
            if self._has_workspace or (also and any(scope._has_workspace for scope in also)):
                extra = _workspace_reads(pending)
            tensors = tuple(entry.tensor for entry in pending) + extra
            if dispatch and fixed:
                tensors += tuple(value for workspace in fixed for value in workspace.tensors)
            yield tensors
        finally:
            _collectors.consuming = previous
            del pending, fixed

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
        worker_save = False
        if groups:
            owner = (get_ident(), torch.cuda.current_stream(self._device.index).cuda_stream)
            for group in groups:
                worker_save |= group._worker_owner is not None
                group._check_forward(self._device, owner)
                # Torch invokes only the innermost hook. Combine the active
                # selectors on the original range before making any copy.
                if not copied and group is not self and group._targets:
                    copied = _overlaps(bounds, group._targets)
        if copied:
            tensor = tensor.clone()
            bounds = span(tensor)
        versions = ()
        if not copied and bounds[0] < bounds[1] and getattr(_collectors, "reads", ()):
            versions = _read_versions(value, bounds)
        packed = _Packed(tensor, bounds)
        if worker_save:
            packed.worker_save = True
        if versions:
            packed.read_versions = versions
        if groups and bounds[0] < bounds[1]:
            packed.workspaces = getattr(_collectors, "workspaces", ())
            for workspace in packed.workspaces:
                workspace.anchors.add(packed)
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
            if packed.workspaces:
                self._has_workspace = True
            self._pending.add(packed)
