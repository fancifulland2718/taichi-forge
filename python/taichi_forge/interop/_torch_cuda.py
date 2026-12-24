"""Strict borrowing for ordinary CUDA kernels and Torch operations."""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, partial
from threading import RLock, get_ident, local
from uuid import UUID
from weakref import WeakKeyDictionary, finalize, ref

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import _torch_saved, impl
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.enums import AutodiffMode
from taichi_forge.lang.matrix import MatrixNdarray, MatrixType, VectorNdarray
from taichi_forge.lang.util import _reuse_traceback_formatting
from taichi_forge.types import ndarray_type, primitive_types, template
from taichi_forge.types.utils import is_signed

from ._dlpack import ExternalDenseView
from ._vulkan_cuda import current_cuda_device_uuid

_DENSE_ARRAYS = (ScalarNdarray, VectorNdarray, MatrixNdarray)
_ACCESS_ARRAYS = _DENSE_ARRAYS + (ExternalDenseView,)
# Only a canonical export has the runtime's stream-ordered allocation
# lease. A second DLPack wrapper can have the very same data pointer.
_native_exports = WeakKeyDictionary()
_warp_scope_lock = RLock()
_warp_binding = local()


@lru_cache(maxsize=1)
def _device(generation):
    import torch

    target = UUID(bytes=current_cuda_device_uuid())
    for index in range(torch.cuda.device_count()):
        identity = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if identity is not None and UUID(str(identity)) == target:
            return torch.device("cuda", index)
    raise RuntimeError("Torch cannot match the Forge CUDA device UUID")


def _can_export():
    return (
        hasattr(_ti_core, "_torch_cuda_array_capsule")
        and hasattr(_ti_core, "_check_torch_cuda_context")
        and hasattr(_ti_core, "_cuda_ndarray_span")
    )


def capabilities():
    """Describe the borrowing contract without importing Torch or synchronizing."""
    return {
        "provider": "torch_cuda",
        "cuda_backend": impl.current_cfg().arch == _ti_core.Arch.cuda,
        "strict_device_binding": hasattr(_ti_core.KernelLaunchContext, "_set_arg_cuda_array"),
        "requires_at_launch": ("matching_cuda_uuid", "torch_allocator", "compact_tensor"),
        "copy_fallback": False,
        "cuda_graph_capture": False,
        "scoped_byte_dependencies": True,
        "warp_stream_scope": True,
        "warp_stream_query": True,
        "saved_values": True,
        "saved_group": True,
        "saved_group_protection": True,
        "saved_group_snapshot": True,
        "saved_group_workspace": True,
        "saved_group_workers": True,
        "saved_group_call_backward": True,
        "saved_workspace": True,
        "saved_workspace_call": True,
        "saved_workspace_fixed_reads": True,
        "saved_workspace_prepare_backward": True,
        "retirements": True,
        "retirement_final_read": True,
        "retirement_final_call": True,
        "retirement_final_borrow": True,
        "retirement_fork": True,
        "retirement_readers": True,
        "retirement_reader_call": True,
        "retirement_prepared_call": True,
        "retirement_deferred_call": True,
        "retirement_command_limit": True,
        "retirement_submit_read": True,
        "retirement_scoped_submit_read": True,
        "retirement_adopt_result": True,
        "retirement_adopt_results": True,
        "deferred_read": True,
        "deferred_read_fanout": True,
        "deferred_read_snapshot": True,
        "deferred_read_packing": True,
        "deferred_batch_read": True,
        "batch_zero": True,
        "batch_reentrant_reservations": True,
        "guarded_handoff_registration": True,
        "strided_deferred_read": True,
        "declared_access": True,
        "reads_across_stages": True,
        "readback": True,
        "pipeline_readback": True,
        "pipeline_retire_completed": True,
        "direct_readback": True,
        "readback_native_views": _can_export(),
        "readback_values": True,
        "pipeline_forge_out": _can_export(),
        "worker_handoff": True,
        "submission": True,
        "submission_call": True,
        "submission_reads": True,
        "submission_native_views": _can_export(),
        "device_query": True,
        "worker_apply": True,
        "worker_saved_outputs": True,
        "worker_readback": True,
        "worker_retire_readbacks": True,
        "worker_join": True,
        "worker_join_reads": True,
        "worker_forge_inputs": _can_export(),
        "worker_forge_out": _can_export(),
        "worker_forge_out_tuple": _can_export(),
        "worker_deferred_reads": True,
        "input_packing": True,
        "string_templates": True,
        "strided_torch_stages": True,
        "pipeline_publish": True,
        "pipeline_fresh_tuple": True,
        "deferred_results": True,
        "deferred_call": True,
        "rebind_result_aliases": True,
        "strided_result_subviews": True,
        "pipeline_write_status": True,
        "shared_pipeline_order": True,
        "pipeline_return_only": True,
        "pipeline_snapshot_reads": True,
        "pipeline_snapshot_saved": True,
        "deferred_read_overlap": True,
        "backward_writes": True,
        "cached_array_shapes": hasattr(_ti_core, "_TorchCudaArrayLayout"),
        "cached_mixed_shapes": hasattr(getattr(_ti_core, "_TorchCudaArrayLayout", None), "bind_mixed"),
        "forge_ndarray_export": _can_export(),
        "torch_dlpack_alias": hasattr(getattr(_ti_core, "_ExternalDenseStorage", None), "_cuda_dlpack_base"),
        "requires_at_export": ("shared_primary_context", "stream_ordered_allocation", "dense_ndarray"),
    }


def _cuda_runtime():
    runtime = impl.get_runtime()
    if runtime.prog is None or runtime.prog.config().arch != _ti_core.Arch.cuda:
        raise RuntimeError("Torch CUDA borrowing requires ti.init(arch=ti.cuda)")
    return runtime


def torch_cuda_device():
    """Return the Torch device matching this Forge CUDA runtime by UUID.

    Does not select a device or initialize Forge. Query again after reset.
    """
    _cuda_runtime()
    return _device(impl.runtime_generation())


def _streams():
    import torch

    runtime = _cuda_runtime()
    if not hasattr(_ti_core.KernelLaunchContext, "_set_arg_cuda_array"):
        raise RuntimeError("The installed Forge extension lacks strict CUDA borrowing")
    if runtime.target_tape is not None or runtime.fwd_mode_manager is not None or runtime.grad_replaced:
        raise RuntimeError("Torch CUDA borrowing does not support Forge automatic differentiation")
    device = _device(impl.runtime_generation())
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Set the current Torch device to the Forge device {device}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Torch CUDA borrowing does not support CUDA Graph capture")
    # The UUID match already resolved the index. Avoid re-parsing a
    # torch.device for each query, but always fetch the actual streams.
    index = device.index
    return runtime.prog, device, torch.cuda.current_stream(index), torch.cuda.default_stream(index)


def _check_warp_device(requested, device):
    if requested is not None:
        import torch

        requested = torch.device(requested)
        if requested.type != "cuda" or requested.index not in (None, device.index):
            raise ValueError(f"Forge CUDA is running on {device}, received {requested}")


def current_torch_cuda_warp_stream(device=None):
    """Return the live Warp stream inside torch_cuda_warp_stream on this thread.

    Use at a nested plan lookup or launch. Reject a changed runtime,
    device or stream before using the plan. This never binds a stream,
    orders work or extends the lifetime of the enclosing scope.
    """
    binding = getattr(_warp_binding, "current", None)
    if binding is None:
        raise RuntimeError("Expected an active torch_cuda_warp_stream scope on this thread")
    import warp as wp

    generation, target, stream, handle = binding
    if generation != impl.runtime_generation():
        raise RuntimeError("Warp stream scope belongs to an earlier Forge runtime")
    _, bound, current, _ = _streams()
    _check_warp_device(device, bound)
    if (
        current.cuda_stream != handle
        or wp.get_device() is not target
        or wp.get_stream(target) is not stream
        or (stream.cuda_stream or 0) != handle
    ):
        raise RuntimeError("Torch or Warp changed device or stream inside the Warp stream scope")
    if target.is_capturing:
        raise RuntimeError("Warp stream scopes do not support graph capture")
    return stream


@contextmanager
def torch_cuda_warp_stream(device=None, *, expected=None):
    """Bind implicit Warp launches to the current Torch stream for this scope.

    Initialize Warp first. Only the same primary CUDA device is supported.
    Pass a Torch device to check it on entry. Nested helpers can query
    current_torch_cuda_warp_stream() without passing the stream through.
    Yield the active Warp stream, restoring the previous device and stream
    on exit. For a stream-bound plan pass its live Warp stream as expected
    to require the same stream on entry, including backward or reuse.
    No synchronization or ownership transfer is implied. Use inside
    an ordered access, worker or reader scope and submit all work there.
    Serialize independent changes to Warp's device and stream externally.
    """
    import warp as wp

    # Warp's implicit device and streams are shared mutable state. Nested
    # submissions on this thread are fine. Never block a competing submitter
    # that an enclosing operation might itself be waiting for.
    if not _warp_scope_lock.acquire(blocking=False):
        raise RuntimeError("Concurrent Warp stream scopes are unsupported")
    try:
        _, bound, current, _ = _streams()
        _check_warp_device(device, bound)
        target = wp.device_from_torch(bound)
        if (
            not target.is_cuda
            or not target.is_primary
            or target.ordinal != bound.index
            or UUID(str(target.uuid).removeprefix("GPU-")) != UUID(bytes=current_cuda_device_uuid())
        ):
            raise RuntimeError("Warp must use the Forge primary CUDA device")
        if expected is not None:
            if not isinstance(expected, wp.Stream):
                raise TypeError("Expected a live Warp stream for a stream-bound plan")
            if expected.device is not target or (expected.cuda_stream or 0) != current.cuda_stream:
                raise RuntimeError("Warp plan requires its original device and CUDA stream")
        if target.is_capturing:
            raise RuntimeError("Warp stream scopes do not support graph capture")
        # Other modules may have changed Warp since an earlier submission.
        # Inspect the actual stream even for a repeated Torch handle.
        with wp.ScopedDevice(target):
            previous = wp.get_stream(target)
            stream = previous
            try:
                if (previous.cuda_stream or 0) != current.cuda_stream:
                    stream = expected if expected is not None else wp.stream_from_torch(current)
                    wp.set_stream(stream, device=target, sync=False)
                # A copied Python context must not carry a live binding
                # past scope exit or onto another submission thread.
                outer = getattr(_warp_binding, "current", None)
                _warp_binding.current = (impl.runtime_generation(), target, stream, current.cuda_stream)
                try:
                    yield stream
                finally:
                    _warp_binding.current = outer
            finally:
                if wp.get_stream(target) is not previous:
                    wp.set_stream(previous, device=target, sync=False)
    finally:
        _warp_scope_lock.release()


@contextmanager
def _handoff(source, target):
    # Queue the return edge even if a later command fails after submission.
    if source.cuda_stream == target.cuda_stream:
        yield
        return
    target.wait_stream(source)
    try:
        yield
    finally:
        try:
            source.wait_stream(target)
        except BaseException:
            # The caller may retry or retire native storage as soon as
            # the enclosing access or pipeline releases its guards.
            target.synchronize()
            raise


@contextmanager
def torch_cuda_submission(device=None, inputs=(), *, reads=()):
    """Run a mixed eager batch on the Forge CUDA stream and return it once.

    Enter with ready Torch-owned read-only inputs, optionally including
    None for unused gradients. Their layouts need not be compact. This
    scope orders streams and records allocator use without packing data.
    Each kernel still checks its own bindings. Supply the expected Torch
    device to reject a mismatched batch before entering the body.

    Declare additional read-only tensors used through closures or
    workspace fields in reads. These may also be views of canonical
    torch_cuda_view exports of the current runtime. No independent
    DLPack wrappers. Keep all inputs stable until the handoff.

    Yield the original stream if it differs, otherwise None. Before exit,
    call result.record_stream(caller) on Torch outputs escaping to a
    different caller stream. Join other workers inside the scope. Keep
    saved values and independent native storage protected separately.
    Use torch_cuda_call for automatic registration of fresh results.
    """
    import torch

    _, bound, caller, default = _streams()
    if device is not None:
        expected = torch.device(device)
        if expected.type != "cuda" or expected.index not in (None, bound.index):
            raise ValueError(f"Forge CUDA is running on {bound}, received {expected}")
    if not isinstance(inputs, (tuple, list)):
        raise TypeError("Pass submission inputs as a tuple or list")
    if not isinstance(reads, (tuple, list)):
        raise TypeError("Pass submission reads as a tuple or list")
    positional = tuple(value for value in inputs if value is not None)
    captures = tuple(value for value in reads if value is not None)
    reads = positional + captures
    register = []
    seen = set()
    for i, value in enumerate(reads):
        if not isinstance(value, torch.Tensor) or value.device != bound:
            raise TypeError(f"Expected Torch tensors on {bound} or None")
        if value.layout != torch.strided or value.is_nested:
            raise ValueError("Submission inputs require dense strided tensors")
        storage = value.untyped_storage()
        if not storage.resizable():
            if i < len(positional):
                raise ValueError("Submission inputs require dense Torch-owned storage")
            if _native_exports.get(storage) != impl.runtime_generation():
                raise ValueError("Expected Torch storage or a current Forge CUDA export in reads")
            # These accesses are submitted on the native retirement stream.
            # Keep the lease through the return edge, not record_stream().
            continue
        if not captures or i < len(positional) or storage not in seen:
            register.append(value)
        if captures:
            seen.add(storage)

    switch = caller != default
    with torch.cuda.stream(default) if switch else nullcontext():
        if switch and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Torch CUDA submission does not support CUDA Graph capture")
        with _torch_saved.external_access(reads, ()) if reads else nullcontext(), _handoff(caller, default):
            for value in register:
                value.record_stream(default)
            # A saved DLPack alias can have its own version counter.
            # Let save hooks watch overlapping declared inputs as well.
            # Workspace growth can allocate many arrays with common call sites.
            with _torch_saved._ReadStage(reads) if reads else nullcontext(), _reuse_traceback_formatting():
                yield caller if switch else None


def torch_cuda_call(operation, *inputs, device=None, reads=()):
    """Run one mixed eager submission and register its results on the caller.

    Pass ready read-only Torch CUDA tensors or None positionally. The
    operation receives them unchanged on the Forge default stream. Return
    one fresh Torch tensor or a flat tuple of them, optionally with None
    entries for missing gradients. Views of fresh storage are allowed.
    No layout conversion, copying or detaching is performed here.

    Declare captured tensors in reads as for torch_cuda_submission.
    They share the same guards and result alias checks as positional
    inputs but are not passed to the operation.

    Keep all work on that stream or join it there before returning, even
    on error. Use torch_cuda_submission for other return structures. A
    separate handoff is needed for consumers beyond the entering stream.
    """
    import torch

    if not isinstance(reads, (tuple, list)):
        raise TypeError("Pass submission reads as a tuple or list")
    reads = tuple(reads)
    declared = inputs + reads
    with torch_cuda_submission(device, inputs, reads=reads) as caller:
        result = operation(*inputs)
        bound = caller.device if caller is not None else torch_cuda_device()
        values = _submission_outputs(result, declared, bound, torch)
        if caller is not None:
            for value in values:
                value.record_stream(caller)
        return result


def _submission_outputs(result, declared, bound, torch):
    """Validate the entire result, including empty aliases, before publishing."""
    outputs = result if isinstance(result, tuple) else (result,)
    values = tuple(value for value in outputs if value is not None)
    if not values:
        raise ValueError("Return at least one fresh CUDA tensor")
    sources = tuple(_storage_bounds(t) for t in declared if t is not None)
    for value in values:
        if not isinstance(value, torch.Tensor) or value.device != bound:
            raise TypeError(f"Expected a Torch tensor on {bound} or a flat tuple of results")
        if value.layout != torch.strided or value.is_nested or not value.untyped_storage().resizable():
            raise ValueError("Submission results require dense Torch-owned storage")
        bounds = _storage_bounds(value)
        if _torch_saved._overlaps(bounds, sources) or (
            bounds[0] == bounds[1]
            and any(t is not None and t.untyped_storage() is value.untyped_storage() for t in declared)
        ):
            raise ValueError("Submission results require fresh storage, not input aliases")
        if _torch_saved._live:
            _torch_saved.check(bounds, reader=True)
    return values


def _forge_destinations(out, scope):
    multiple = isinstance(out, tuple)
    destinations = tuple(out) if multiple else (out,)
    if not destinations or not all(isinstance(array, _DENSE_ARRAYS) for array in destinations):
        raise TypeError(f"{scope} out requires a dense Forge ndarray or a nonempty tuple of them")
    if multiple and len(set(map(id, destinations))) != len(destinations):
        raise ValueError(f"{scope} out requires distinct destinations")
    return multiple, destinations


def _check_forge_result(result, multiple, targets, destinations, scope):
    # _export detaches a distinct handle for each call. An old
    # result cannot select a new write to the same allocation.
    returned = result if multiple else (result,)
    if not isinstance(returned, tuple) or len(returned) != len(targets):
        raise ValueError(f"Return the original {scope} out tensors in order")
    for value, target, array in zip(returned, targets, destinations):
        base = array._torch_cuda_export
        if (
            value is not target
            or target.requires_grad
            or target.dtype != base.dtype
            or not target.is_set_to(base)
            or target.is_conj()
            or target.is_neg()
        ):
            raise ValueError(f"Return the original {scope} out tensor with unchanged layout and binding")


class _WorkerCall:
    """An apply submission. Failed calls keep their loans until group exit."""

    __slots__ = (
        "inputs", "reads", "sources", "writes", "outputs", "results",
        "stream", "event", "index", "native", "host_only", "__weakref__",
    )

    def __init__(self, sources, native):
        self.native = native
        self.host_only = False
        self.inputs = ExitStack()
        self.writes = ExitStack()
        self.sources = sources
        self.outputs = self.results = ()

    def close(self):
        # A retained join error can keep its last iterated call alive.
        self.results = ()
        self.event = None
        self.writes.close()
        self.inputs.close()
        self.native = ()


class _TorchCudaWorkers:
    """Join independent workers at their last declared uses on the caller stream."""

    def __init__(self, owner, default, saves=None):
        self._owner = owner
        self._default = default
        self._saves = saves
        self._native_events = {}
        self._native_joined = {}
        self._thread = get_ident()
        self._generation = impl.runtime_generation()
        self._busy = False
        self._events = {}
        self._calls = {}
        self._readbacks = {}
        self._pending = {}
        self._read_index = None
        self._submitted = 0
        self._joined = {}
        self._outputs = _torch_saved._Intervals()
        self._sources = _torch_saved._Intervals()

    def _check_owner(self):
        import torch

        if self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("CUDA worker group is closed, on another thread or from a previous runtime")
        if self._busy:
            raise RuntimeError("Cannot nest submissions to a CUDA worker group")
        if torch.cuda.current_stream() != self._owner:
            raise RuntimeError("Submit CUDA workers from the group's entering stream")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CUDA workers do not support CUDA Graph capture")

    def on(self, stream):
        """Submit on this worker. Exit marks the end of its shared accesses."""
        return self._on(stream, False)

    @contextmanager
    def _on(self, stream, native):
        import torch

        self._check_owner()
        owner = self._owner
        if self._saves is not None:
            self._saves._check_workers(owner.device, owner.cuda_stream)
        if not isinstance(stream, torch.cuda.Stream) or stream.device != owner.device:
            raise TypeError("Expected a Torch CUDA stream on the group's device")
        self._busy = True
        try:
            caller_edge = stream != owner
            # Native allocation, Forge production and retirement are ordered
            # on the default stream. The caller may be a third stream.
            native_edge = native and owner != self._default and stream != self._default
            if not caller_edge and not native_edge:
                yield
                return
            with torch.cuda.stream(stream) if caller_edge else nullcontext():
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("CUDA workers do not support CUDA Graph capture")
                if caller_edge:
                    stream.wait_stream(owner)
                if native_edge:
                    stream.wait_stream(self._default)
                try:
                    if self._saves is not None and caller_edge:
                        with self._saves._worker(stream.cuda_stream):
                            yield
                    else:
                        yield
                finally:
                    # Use the same prefix for both recipients, including on
                    # partial failure. Later Torch-only work must not extend it.
                    try:
                        event = stream.record_event()
                    except BaseException:
                        # The caller can reuse Torch storage on exit too.
                        # No event covers this last submission.
                        stream.synchronize()
                        raise
                    if caller_edge:
                        self._events[stream.cuda_stream] = event
                    if native_edge:
                        self._native_events[stream.cuda_stream] = event
        finally:
            self._busy = False

    def apply(self, stream, operation, *inputs, out=None):
        """Submit an independent Torch operation and transfer allocator use.

        Provide ready read-only Torch CUDA tensors or exportable Forge
        ndarrays, directly or via pending reads. The operation receives
        Torch tensors. A pending read is consumed on operation entry. Its
        guard transfers to the group through join, even on partial failure.
        Return a tensor or nonempty tuple in fresh Torch storage. To
        write disjoint Forge arrays, pass out=array or a nonempty tuple
        of arrays. Write and return the supplied tensors in order with
        unchanged layouts and bindings. Join any one returned tensor to
        publish the entire call. join_reads alone publishes no writes.
        Fresh outputs may already be saved for backward in this call.
        Joining them permits reads and leaves the original saves intact.
        A failed operation may have modified any of the destinations.

        Native accesses also return to the Forge default stream. Consume
        fresh results on the entering stream after join or group exit.
        The returned out view shares native storage. Order later uses
        on non-default streams with torch_cuda_access or a pipeline.
        This does not order hidden work or preserve values for backward.
        """
        return self._apply(stream, operation, inputs, out, None)

    def readback(self, stream, operation, *inputs, reader=None, pack=True, as_values=False):
        """Submit a read-only worker operation whose results go only to the host.

        Use apply's input rules. Return fresh detached, compact CUDA tensors
        accepted by torch_cuda_readback, as one tensor or a nonempty tuple.
        Copy on the worker or pass a separate reader stream. The caller need
        not join device results or retain the inputs. Do not use hidden
        aliases of the results outside the operation.

        Successful ticket.wait() between submissions on the group's thread
        releases input guards for this and earlier readbacks on the same
        worker. This does not make their host results ready. For earlier
        reuse, join_reads() orders production without waiting for the copy. A failed
        submission may still hold inputs until exit. Outstanding tickets
        remain valid after exit. Polling alone does not release guards.
        """
        import torch

        if reader is not None and (not isinstance(reader, torch.cuda.Stream) or reader.device != self._owner.device):
            raise TypeError("Expected a reader stream on the worker group's device")
        if type(pack) is not bool or type(as_values) is not bool:
            raise TypeError("pack and as_values must be bools")
        return self._apply(stream, operation, inputs, None, (reader, pack, as_values))

    def _apply(self, stream, operation, inputs, out, transfer):
        import torch

        def storage(tensor):
            if not isinstance(tensor, torch.Tensor) or tensor.device != self._owner.device:
                raise TypeError("Expected Torch CUDA tensors on the worker group's device")
            if tensor.layout != torch.strided or tensor.is_nested:
                raise BufferError("Worker operations require dense strided tensors")
            if not tensor.untyped_storage().resizable():
                raise ValueError("Worker operations require Torch-owned storage")
            return _storage_bounds(tensor)

        if out is not None:
            multiple, destinations = _forge_destinations(out, "Worker")
        resolve = out is not None or any(isinstance(t, _WORKER_INPUTS) for t in inputs)
        native = out is not None or (resolve and any(_native_source(t) for t in inputs))
        with self._on(stream, native):
            pins = deferred = ()
            if resolve:
                prog, device, _, _ = _streams()
                resolved, sources, pins, deferred = [], [], [], {}
                for source in inputs:
                    value = source
                    if isinstance(source, _DeferredRead):
                        value = source._resolve()
                        deferred.setdefault(source, value)
                    elif isinstance(source, _DENSE_ARRAYS):
                        value = _export(source, prog, device, torch)
                    if _native_source(source):
                        pins.append(value.untyped_storage())
                        sources.append(_storage_bounds(value))
                    else:
                        sources.append(storage(value))
                    resolved.append(value)
                inputs = tuple(resolved)
                if out is not None:
                    targets = tuple(_export(array, prog, device, torch) for array in destinations)
                    pins.extend(t.untyped_storage() for t in targets)
            else:
                sources = tuple(storage(tensor) for tensor in inputs)
            if any(self._outputs.overlaps(*bounds) for bounds in sources):
                raise ValueError("Consume worker results only after group exit or explicit join")
            call = _WorkerCall(sources, pins)
            call.reads = call.inputs.enter_context(_torch_saved.external_access(inputs, ()))
            try:
                if out is not None:
                    # Reserve before dispatch, after acquiring this call's
                    # reads. Overlapping inputs and independent saves must
                    # fail before the operation or any ticket consumption.
                    # Acquire separately so a later target also conflicts
                    # with earlier writes. Unwind the entire set on failure.
                    for target in targets:
                        call.writes.enter_context(_torch_saved.external_access((), (target,)))
                for tensor in inputs:
                    if not native or tensor.untyped_storage().resizable():
                        tensor.record_stream(stream)
                saves = [] if out is None and transfer is None else None
                stage = _torch_saved._ReadStage(inputs, output_saves=saves)
                if deferred:
                    stage = _consume_deferred(stage, deferred)
                with stage:
                    # Register only once dispatch can start. The original
                    # tickets close on exit, but the group retains the read
                    # reservations even when the operation partially fails.
                    self._read_index = None
                    self._calls[call] = None
                    for bounds in sources:
                        self._sources.acquire(*bounds)
                    if out is None:
                        result = operation(*inputs)
                    else:
                        result = operation(*inputs, out=targets if multiple else targets[0])
            except BaseException:
                if call not in self._calls:
                    call.close()
                raise
            if out is not None:
                _check_forge_result(result, multiple, targets, destinations, "worker")
                outputs = targets
                ranges = tuple(_storage_bounds(tensor) for tensor in targets)
            else:
                outputs = result if isinstance(result, tuple) else (result,)
                if not outputs:
                    raise ValueError("Return at least one fresh worker tensor")
                ranges = tuple(storage(tensor) for tensor in outputs)
                for tensor, bounds in zip(outputs, ranges):
                    # Empty tensors still need an unambiguous pending call.
                    if id(tensor) in self._pending or self._sources.overlaps(*bounds) or self._outputs.overlaps(*bounds):
                        raise ValueError("Worker operations must return fresh storage")
                if transfer is None:
                    call.writes.enter_context(_torch_saved.worker_publication(outputs, saves))
                    for tensor in outputs:
                        tensor.record_stream(self._owner)
            if transfer is None:
                call.outputs = ranges
                for bounds in ranges:
                    self._outputs.acquire(*bounds)
        call.stream = stream.cuda_stream
        call.event = (
            self._native_events.get(call.stream) if stream == self._owner and native else self._events.get(call.stream)
        )
        self._submitted += 1
        call.index = self._submitted
        if transfer is not None:
            # The input loan ends at production. Only the fresh Torch
            # results reach the copy stream, where readback records their
            # allocator use. No pending device result escapes this call.
            reader, pack, as_values = transfer
            if reader is None:
                reader = stream
            self._busy = True
            try:
                with torch.cuda.stream(reader):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("CUDA workers do not support CUDA Graph capture")
                    if reader != stream:
                        # A worker running on the owner may have needed
                        # no return edge at all.
                        if call.event is None:
                            call.event = stream.record_event()
                        reader.wait_event(call.event)
                    ticket = torch_cuda_readback(outputs, pack=pack, as_values=as_values)
                if call.event is None:
                    # On the owner with no separate reader, the copy
                    # event also proves completion of the operation.
                    call.event = ticket._event
                ticket._worker = ref(self), ref(call)
                if call.stream not in self._readbacks:
                    self._readbacks[call.stream] = OrderedDict()
                self._readbacks[call.stream][call] = None
                call.host_only = True
                return ticket
            finally:
                self._busy = False
        call.results = outputs
        # The call keeps the actual objects alive until their ids are retired.
        for tensor in outputs:
            self._pending[id(tensor)] = call
        return result

    def join(self, *results):
        """Order selected apply calls on the entering stream without a host wait.

        Pass original pending output tensors. Any member selects the whole
        call. Unselected calls retain their guards, even on the same stream.
        For out=, join the returned tensor, then pass the original Forge
        array to a subsequent apply. Use fresh results on the entering stream.
        """
        self._check_owner()
        if not results:
            raise ValueError("Expected at least one pending worker result")
        selected = {self._pending.get(id(t)) for t in results}
        if None in selected:
            raise ValueError("Expected original pending results from this worker group")

        self._wait_for_calls(selected)
        for call in selected:
            del self._calls[call]
            for tensor in call.results:
                self._pending.pop(id(tensor), None)
            self._release_reads(call)
            for bounds in call.outputs:
                self._outputs.release(*bounds)
            call.close()

    def join_reads(self, *buffers):
        """Order pending apply readers of these buffers on the entering stream.

        Returns the number of matched calls. A match releases all reads of
        the call, including its other inputs. Results still require join or
        group exit. Gaps in strided spans count. This cannot order hidden
        accesses or release other groups, saved values or pending tickets.
        Use a checked write after the handoff.
        """
        import torch

        self._check_owner()
        if not buffers:
            raise ValueError("Expected at least one CUDA buffer")
        prog, device, _, _ = _streams()
        targets = tuple(_buffer_span(buffer, prog, device, torch) for buffer in buffers)
        targets = tuple((lo, hi) for lo, hi in targets if self._sources.overlaps(lo, hi))
        if not targets:
            return 0

        # Match the actual views. A different row of the same allocation
        # can stay in flight. Index a large queue only for range queries.
        if len(self._calls) > 16:
            if self._read_index is None:
                self._read_index = _torch_saved._ReadIndex(
                    (call, lo, hi) for call in self._calls for lo, hi in call.reads if lo < hi
                )
            # New submissions invalidate the index. Retired readers have
            # empty reads and keep no tensors alive in the old entries.
            selected = {
                call
                for lo, hi in targets
                for call, start, end in self._read_index.candidates(lo, hi)
                if call.reads and lo < end and start < hi
            }
        else:
            selected = [
                call for call in self._calls if any(_torch_saved._overlaps(bounds, targets) for bounds in call.reads)
            ]
        if any(not call.results and not call.host_only for call in selected):
            raise RuntimeError("A failed worker call still reads this buffer. Exit the group first.")
        self._wait_for_calls(selected)
        for call in selected:
            self._release_reads(call)
        return len(selected)

    def _release_reads(self, call):
        for bounds in call.sources:
            self._sources.release(*bounds)
        call.sources = call.reads = ()
        call.inputs.close()
        call.native = ()
        if call.host_only:
            del self._calls[call]
            queue = self._readbacks[call.stream]
            del queue[call]
            if not queue:
                del self._readbacks[call.stream]
            call.close()

    def _release_readback_prefix(self, last):
        # All earlier producers on this worker are done, even if their
        # copies are still in flight on other readers. Only retire calls
        # with no public device results. Keep failed submissions guarded.
        queue = self._readbacks[last.stream]
        while queue:
            call = next(iter(queue))
            for events in (self._events, self._native_events):
                if events.get(call.stream) is call.event:
                    del events[call.stream]
            self._release_reads(call)
            if call is last:
                break

    def _complete_readback(self, call):
        if call in self._calls:
            self._busy = True
            try:
                self._release_readback_prefix(call)
            finally:
                self._busy = False

    def retire_readbacks(self):
        """Poll readback producers and release completed input guards.

        Call between submissions on the entering stream. Returns the
        number of retired calls, including those with discarded tickets.
        Does not wait, consume tickets, publish apply results or release
        failed submissions. Always wait on a ticket to use its host data.
        """
        self._check_owner()
        self._busy = True
        try:
            # Finish all queries before mutating any reservation. A late
            # query failure leaves the complete set available for retry.
            ready = []
            for queue in self._readbacks.values():
                for call in reversed(queue):
                    if call.event.query():
                        ready.append(call)
                        break
            before = len(self._calls)
            for call in ready:
                self._release_readback_prefix(call)
            return before - len(self._calls)
        finally:
            self._busy = False

    def _wait_for_calls(self, selected):
        # Select by submission order, irrespective of result order. An earlier
        # call on a stream already joined still holds its own access guards.
        latest = {}
        native = {}
        for call in selected:
            key = call.stream
            if call.event is None:
                continue
            if key in self._events and call.index > self._joined.get(key, 0):
                prior = latest.get(key)
                if prior is None or prior.index < call.index:
                    latest[key] = call
            if call.native and key in self._native_events and call.index > self._native_joined.get(key, 0):
                prior = native.get(key)
                if prior is None or prior.index < call.index:
                    native[key] = call

        # Keep all guards and return edges intact if either wait fails.
        for call in latest.values():
            self._owner.wait_event(call.event)
        for call in native.values():
            self._default.wait_event(call.event)
        for key, call in latest.items():
            self._joined[key] = call.index
            if self._events[key] is call.event:
                del self._events[key]
        for key, call in native.items():
            self._native_joined[key] = call.index
            if self._native_events[key] is call.event:
                del self._native_events[key]

    def _close(self):
        self._thread = None
        try:
            for event in self._native_events.values():
                self._default.wait_event(event)
            for event in self._events.values():
                self._owner.wait_event(event)
        except BaseException:
            # A failed final return cannot be retried once the group closes.
            # Cover both recipients before dropping reservations. On a
            # shared worker the latest caller event also covers the last
            # native access. Never sample an unrelated live stream tail.
            pending = self._native_events.copy()
            pending.update(self._events)
            for event in pending.values():
                event.synchronize()
            raise
        finally:
            self._native_events.clear()
            self._native_joined.clear()
            self._events.clear()
            self._pending.clear()
            self._readbacks.clear()
            self._joined.clear()
            self._read_index = None
            self._outputs = self._sources = None
            for call in reversed(self._calls):
                call.close()
            self._calls.clear()


@contextmanager
def torch_cuda_workers(*, saves=None):
    """Join declared CUDA work before leaving an enclosing access or read stage.

    Inside the stage, submit independent work with workers.on(stream).
    The worker receives preceding caller work and returns an event even
    on exceptions. Use results on the caller stream after group exit
    or explicitly join selected apply results earlier.
    With on(), keep shared storage alive in the enclosing stage. For
    independent read-only Torch calls with fresh results, apply() also
    records allocator use. Neither can discover undeclared work.

    Pass the sole enclosing torch_cuda_saved_group(protect=True) as
    saves to include worker forwards and nested Forge save hooks. Finish
    the workers before calling consume() on the original stream. Select
    worker snapshots at forward time. Keep separate workspace aliases
    fixed and use only autograd operations that return to the caller.
    """
    _, device, owner, default = _streams()
    if saves is not None and not isinstance(saves, _torch_saved.SavedValues):
        raise TypeError("Expected a protected Torch CUDA saved group")
    with saves._workers(device, owner.cuda_stream) if saves is not None else nullcontext():
        workers = _TorchCudaWorkers(owner, default, saves)
        try:
            yield workers
        finally:
            workers._close()


def torch_cuda_view(array):
    """Alias a Forge CUDA ndarray or a direct Torch CUDA DLPack import.

    The alias pins the original allocation, including across runtime reset.
    Prepare once and reuse. Creation does not transfer stream ownership.
    On non-default streams use torch_cuda_access or torch_cuda_pipeline.
    """
    import torch

    prog, device, _, _ = _streams()
    return _export(array, prog, device, torch)


def _export(array, prog, device, torch):
    if isinstance(array, ExternalDenseView):
        if array._runtime_prog is not prog:
            raise RuntimeError("DLPack view belongs to another runtime")
        array._check_graph_live()
        if array._torch_import is None:
            raise TypeError("Expected a direct DLPack import of a Torch CUDA tensor")
        base = array._torch_import[0]
        if base.device != device:
            raise ValueError(f"Expected Torch tensors on {device}")
        return base.detach()
    if not _can_export():
        raise RuntimeError("The installed Forge extension lacks CUDA ndarray export")
    if not isinstance(array, _DENSE_ARRAYS):
        raise TypeError("Expected a dense Forge ndarray")
    _check_dense(array)
    # Importing twice would give the same bytes independent Torch version
    # counters. Keep one private base per live ndarray, never per pointer.
    # A returned detach shares the counter but not mutable tensor metadata.
    base = getattr(array, "_torch_cuda_export", None)
    if base is None:
        capsule = _ti_core._torch_cuda_array_capsule(prog, array.arr, device.index)
        with torch.inference_mode(False):
            tensor = torch.from_dlpack(capsule)
        if tensor.untyped_storage().resizable():
            raise RuntimeError("Expected fixed DLPack storage for a Forge CUDA view")
        array._check_runtime()
        base = array.__dict__.setdefault("_torch_cuda_export", tensor)
        _native_exports[base.untyped_storage()] = impl.runtime_generation()
    else:
        _ti_core._check_torch_cuda_context(device.index)
    return base.detach()


def _buffer_span(buffer, prog, device, torch):
    if isinstance(buffer, _ACCESS_ARRAYS):
        buffer = _export(buffer, prog, device, torch)
    if not isinstance(buffer, torch.Tensor) or buffer.device != device:
        raise TypeError(f"Expected a Torch tensor on {device} or an eligible Forge array")
    if buffer.layout != torch.strided or buffer.is_nested:
        raise BufferError("Expected a dense strided buffer")
    return _torch_saved.span(buffer)


class _DeferredRead:
    """One future read. Storage lifetime and execution order are independent."""

    def __init__(self, tensor, *, copied=False, native=False):
        self._native = native
        self._snapshot_bytes = tensor.nbytes if copied else 0
        self._thread = get_ident()
        self._generation = impl.runtime_generation()
        self._tensor = tensor
        self._version = tensor._version
        self._active = False
        self._release = self._pin(tensor)

    def _pin(self, tensor):
        bounds = _torch_saved.span(tensor)
        _torch_saved._live.acquire(*bounds)
        # Dropping unsubmitted work cancels it. Never retain the tensor in
        # the callback, or wait for GC to release a completed read.
        try:
            return finalize(self, _torch_saved._live.release, *bounds)
        except BaseException:
            _torch_saved._live.release(*bounds)
            raise

    @property
    def snapshot_bytes(self):
        """Cumulative logical snapshot bytes for this read, including shared copies."""
        return self._snapshot_bytes

    @property
    def closed(self):
        return self._tensor is None

    @property
    def tensor(self):
        """Read-only by contract, available inside the consuming stage."""
        if not self._active:
            raise RuntimeError("Access a deferred tensor only inside its read stage")
        return self._tensor

    def overlaps(self, *buffers):
        """Check if this pending read protects any of the given byte ranges.

        Includes stride gaps. Does not consume, copy, or imply that completing
        this one read is sufficient for reuse.
        """
        import torch

        prog, device, _, _ = _streams()
        targets = [_buffer_span(buffer, prog, device, torch) for buffer in buffers]
        return _torch_saved._overlaps(_torch_saved.span(self._resolve()), targets)

    def close(self):
        """Cancel an unsubmitted read. An active read must finish its handoff."""
        if self._active:
            raise RuntimeError("Cannot cancel an active deferred read")
        if not self.closed:
            if self._thread != get_ident():
                raise RuntimeError("Cancel a deferred read on its submitting thread")
            self._release()
            self._tensor = None

    def _resolve(self):
        if self.closed or self._active:
            raise RuntimeError("Deferred read is closed or already active")
        if self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("Deferred read belongs to another thread or runtime")
        if self._tensor._version != self._version:
            raise RuntimeError("Torch tensor changed version before its deferred read")
        return self._tensor


_WORKER_INPUTS = _DENSE_ARRAYS + (_DeferredRead,)


def _native_source(value):
    # A pending read inherits release ordering only from a known Forge
    # export. Fixed storage alone cannot establish allocator provenance.
    return isinstance(value, _DENSE_ARRAYS) or (isinstance(value, _DeferredRead) and value._native)


def defer_torch_cuda_read(value, *, allow_strided=False, snapshot=(), pipeline=None, pack=False):
    """Reserve CUDA data for one later read stage on the submitting thread.

    Pass the handle to torch_cuda_access, a pipeline read, consume(reads=...),
    workers.apply or torch_cuda_readback with eligible storage, or a proven
    read-only array slot in a batch. With allow_strided=True
    reserve a strided view including gaps. The consumer's own layout and
    copy policy still apply.
    The read stage orders device work and closes it, even on body exceptions.
    Use close() to cancel before submission. Do not mutate the storage via
    Torch or other independent writers.

    Pass a pending read to reserve an independent reader before the original
    enters its stage. By default there is no copy, stream wait or save hook.
    Select storage explicitly in snapshot to copy this value only on overlap.
    A copy is a read stage: between pipeline stages pass pipeline=pipe,
    otherwise provide ready input on the current stream. Check snapshot_bytes
    on the returned handle. Existing reservations keep their original storage.

    With pack=True accept strided inputs and take one compact snapshot
    if noncontiguous or selected by snapshot. Compact inputs otherwise
    remain borrowed. Fork the returned read to share the prepared value.
    This is a point-in-time copy, never refreshed from the source.
    """
    import torch

    if type(allow_strided) is not bool:
        raise TypeError("allow_strided must be a bool")
    if type(pack) is not bool:
        raise TypeError("pack must be a bool")
    prog, device, _, _ = _streams()
    targets = ()
    if not isinstance(snapshot, tuple) or snapshot:
        targets = _snapshot_buffers(snapshot, prog, device, torch, allow_views=True)
    if pipeline is not None:
        if not isinstance(pipeline, _TorchCudaPipeline):
            raise TypeError("Expected a Torch CUDA pipeline")
        pipeline._check_submission()
    native = _native_source(value)
    exported = isinstance(value, _ACCESS_ARRAYS)
    if exported:
        value = _export(value, prog, device, torch)
    elif isinstance(value, _DeferredRead):
        value = value._resolve()
    _check_deferred(value, device, torch, allow_strided or pack)
    tensor = value if exported else value.detach()
    if (pack and not tensor.is_contiguous()) or (
        targets and _torch_saved._overlaps(_torch_saved.span(tensor), map(_torch_saved.span, targets))
    ):
        # Read the resolved view, not the handle. The original reader can
        # still be outstanding when this independent snapshot is consumed.
        # A normal clone preserves dense transposes. Choose the final
        # format here so packing a selected view never needs a second copy.
        def copy(source):
            return source.clone(memory_format=torch.contiguous_format) if pack else source.clone()

        with torch.inference_mode(False):
            if pipeline is None:
                with torch_cuda_access(reads=(tensor,)):
                    result = copy(tensor)
            else:
                result = pipeline.apply(copy, tensor)
        return _DeferredRead(result, copied=True)
    return _DeferredRead(tensor, native=native)


def _check_deferred(value, device, torch, allow_strided):
    if not isinstance(value, torch.Tensor) or value.device != device:
        raise TypeError(f"Expected a Torch tensor on {device} or an eligible Forge array")
    if (
        value.layout != torch.strided
        or value.is_nested
        or (not allow_strided and not value.is_contiguous())
        or value.is_conj()
        or value.is_neg()
    ):
        layout = "strided" if allow_strided else "compact"
        raise BufferError(f"Deferred reads require {layout}, untransformed Torch tensors")
    if value.requires_grad or value.is_inference():
        raise ValueError("Deferred reads require detached data with a Torch version counter")


@contextmanager
def _consume_deferred(order, deferred, *, preflight=None):
    # Keep the write exclusion through the return event. Validation or
    # ordering failures before entry leave every reservation available.
    entered = False
    try:
        with order:
            if preflight is not None:
                preflight()
            # Compilation and ordering may run Python after initial validation.
            # Recheck the whole set before activating even one reservation.
            # A reentrant snapshot can move a still-valid reader, leaving
            # an already prepared operation bound to the old address.
            for item, original in deferred.items():
                if item._resolve() is not original:
                    raise RuntimeError("Deferred read changed during submission")
            for item in deferred:
                item._active = True
            entered = True
            yield
    finally:
        if entered:
            for item in deferred:
                item._active = False
                item.close()


def _resolve_arrays(values, prog, device, torch, deferred=None):
    # Preserve the original tuple (and the old context manager result) for
    # Torch-only calls. Never cache an alias across a storage replacement.
    converted = None
    for i, value in enumerate(values):
        if isinstance(value, _ACCESS_ARRAYS):
            resolved = _export(value, prog, device, torch)
        elif isinstance(value, _DeferredRead):
            if deferred is None:
                raise TypeError("Pass a deferred read only as a read input")
            resolved = value._resolve()
            deferred.setdefault(value, resolved)
        else:
            continue
        if converted is None:
            converted = list(values)
        converted[i] = resolved
    return tuple(converted) if converted is not None else values


def _check_dense(array):
    array._check_runtime()
    if array.grad is not None or array._runtime_affine_exemplar or array._graph_runtime_affine_exemplar:
        raise TypeError("Expected a dense Forge ndarray without gradients")


class _CudaReadback:
    """One independent pinned host allocation and its completion event."""

    def __init__(self, event, host, shapes, sizes, packed, copies, as_values, pipeline, stream):
        self._event = event
        self._host = host
        self._shapes = shapes
        self._sizes = sizes
        self._host_bytes = host.nbytes
        self._as_values = as_values
        self._packed_bytes = host.nbytes if packed else 0
        self._copies = copies
        self._worker = None
        self._prefix = None
        if pipeline is not None and pipeline._loans:
            # The copy follows this stage and the events its stream has
            # actually waited for. Never use later observations of that
            # stream, or keep a pipeline alive through a retained ticket.
            order = pipeline._order
            seen = dict(order.seen.get(stream, ()))
            seen[stream] = order.sequence
            self._prefix = ref(order), pipeline._thread, pipeline._generation, seen
        self._result = None

    @property
    def host_bytes(self):
        """Bytes copied from CUDA to pinned host storage."""
        return self._host_bytes

    @property
    def packed_bytes(self):
        """Bytes written to a temporary CUDA buffer before readback."""
        return self._packed_bytes

    @property
    def copy_count(self):
        """Number of nonblocking CUDA-to-host copies submitted."""
        return self._copies

    def done(self):
        """Query the copy without waiting for later work on the stream."""
        event = self._event
        return self._result is not None or event.query()

    def wait(self):
        """Return CPU tensors or, with as_values=True, flat Python numbers."""
        host, event = self._host, self._event
        if self._result is None:
            event.synchronize()
            if self._as_values:
                # No pinned view escapes. Keep the slot for a retry if
                # waiting or materializing Python values raises.
                self._result = tuple(host.tolist())
                self._host = self._event = None
            else:
                chunks = host.split(self._sizes)
                self._result = tuple(chunk.view(shape) for chunk, shape in zip(chunks, self._shapes))
        if self._worker is not None:
            group, submission = self._worker
            workers, call = group(), submission()
            if workers is None or call is None or workers._thread is None:
                self._worker = None
            elif workers._thread == get_ident() and not workers._busy and workers._generation == impl.runtime_generation():
                workers._complete_readback(call)
                self._worker = None
        if self._prefix is not None:
            owner, thread, generation, seen = self._prefix
            order = owner()
            if order is None or not order.users:
                self._prefix = None
            elif thread == get_ident() and generation == impl.runtime_generation() and not order.busy:
                # An active stage may already have pinned the same range
                # again without recording its newer event yet.
                self._prefix = None
                order.busy = True
                try:
                    order.release_through(seen)
                finally:
                    order.busy = False
        return self._result


def torch_cuda_readback(sources, *, pack=True, as_values=False):
    """Explicitly snapshot compact CUDA values for a later host decision.

    Pass a nonempty tuple or list of detached Torch-owned tensors, dense
    Forge arrays, compact views of current torch_cuda_view exports or
    pending reads of those sources. All must be nonempty and have the
    same dtype (i32, i64, f32 or f64). Provide Torch values ready on the
    current stream. Join pending worker writes first. Native views use
    the same default-stream handoff as their original arrays.

    Each ticket owns its host storage. By default, multiple sources are
    packed on CUDA first. Pass pack=False to copy directly without that
    temporary. Consecutive adjacent slices of the same storage share one
    copy. Check copy_count, packed_bytes and host_bytes separately. Use
    done() to poll and wait() to obtain CPU tensors, even out of order.
    Neither submission nor polling requests a device synchronization.
    For a small host decision, as_values=True makes wait() return a flat
    tuple of Python numbers in source order and release the ticket's
    pinned buffer. Otherwise wait() preserves tensor shapes and storage.
    For values shared inside a CUDA pipeline, use pipeline.readback().
    """
    return _readback(sources, None, pack, as_values)


def _direct_copies(host, values, sizes):
    # Contiguity was checked on every source. Extend a copy only through
    # consecutive elements in the very same storage, never across a gap
    # or merely adjacent allocations. Offsets and sizes are in elements.
    index = offset = copies = 0
    while index < len(values):
        first = values[index]
        size = sizes[index]
        index += 1
        while index < len(values):
            following = values[index]
            if (
                following.untyped_storage() is not first.untyped_storage()
                or following.storage_offset() != first.storage_offset() + size
            ):
                break
            size += sizes[index]
            index += 1
        host.narrow(0, offset, size).copy_(first.as_strided((size,), (1,)), non_blocking=True)
        copies += 1
        offset += size
    return copies


def _readback(sources, pipeline, pack, as_values):
    import torch

    if type(pack) is not bool:
        raise TypeError("pack must be a bool")
    if type(as_values) is not bool:
        raise TypeError("as_values must be a bool")
    if not isinstance(sources, (tuple, list)) or not sources:
        raise TypeError("Expected a nonempty tuple or list of CUDA readback sources")
    prog, device, current, default = _streams()
    sources = tuple(sources)
    deferred = {}
    values = _resolve_arrays(sources, prog, device, torch, deferred)
    register = []
    native = False
    dtype = None
    for source, value in zip(sources, values):
        if not isinstance(value, torch.Tensor) or value.device != device:
            raise TypeError(f"Expected a CUDA readback source on {device}")
        if value.layout != torch.strided or value.is_nested or not value.is_contiguous() or value.is_neg():
            raise BufferError("CUDA readback requires compact, untransformed tensors")
        if value.requires_grad or not value.numel():
            raise ValueError("CUDA readback requires detached, nonempty values")
        if dtype is None:
            dtype = value.dtype
        if value.dtype != dtype or dtype not in (torch.int32, torch.int64, torch.float32, torch.float64):
            raise TypeError("CUDA readback requires one common i32, i64, f32 or f64 dtype")
        if _native_source(source):
            native = True
            continue
        storage = value.untyped_storage()
        if storage.resizable():
            register.append(value)
        elif _native_exports.get(storage) == impl.runtime_generation():
            # A slice of the canonical export shares its allocation lease.
            # An independently imported alias has no such ordering proof.
            native = True
        else:
            raise ValueError("Pass Torch-owned storage, a Forge array or a current Forge CUDA export for readback")

    packed = pack and len(values) > 1
    copies = 1
    shapes = () if as_values else tuple(value.shape for value in values)
    sizes = tuple(value.numel() for value in values)
    with _torch_saved.external_access(values, ()) as bounds:
        # Registration can reenter checked writes to later counters.
        for value in register:
            value.record_stream(current)
        host = torch.empty(sum(sizes), device="cpu", dtype=dtype, pin_memory=True)
        event = None
        if pipeline is None:
            order = _handoff(default, current) if native else nullcontext()
        else:
            # Direct copies share one last-use event after the final copy.
            # A packed transfer has a separate, earlier last use.
            if not packed:
                event = torch.cuda.Event()
            order = pipeline._stage(current, [(lo, hi, False) for lo, hi in bounds], completion=event)
        if deferred:
            order = _consume_deferred(order, deferred)
        with order:
            if native and pipeline is not None:
                pipeline._pin_foreign(current, values, ())
            if len(values) == 1:
                host.copy_(values[0].view(-1), non_blocking=True)
            elif packed:
                staging = torch.cat([value.view(-1) for value in values])
            else:
                copies = _direct_copies(host, values, sizes)
        # For a packed batch the original arrays are no longer needed by
        # the copy. Return the native stream dependency at the end of packing.
        if packed:
            host.copy_(staging, non_blocking=True)
        if event is None:
            event = current.record_event()
    return _CudaReadback(event, host, shapes, sizes, packed, copies, as_values, pipeline, current.cuda_stream)


def torch_cuda_access(*tensors, reads=(), writes=(), across_stages=False):
    """Order a Torch operation between ordinary Forge CUDA submissions.

    Use reads and writes instead of positional arguments to check writes
    before entry and guard shared ranges against reentrant submissions.
    Include in-place uses in writes. Resolved reads precede writes.

    With a Forge ndarray, Torch import or deferred read, yield all resolved
    tensors in order. Torch-only scopes yield None. Enqueue all external work
    on the current Torch stream inside the scope. On exit the Forge default
    stream waits for that work, including on exceptions. No host wait.

    Set across_stages=True with only deferred reads to lend their values
    to several operations on this stream. The outer scope remains read-only
    and consumes the handles on exit. Between operations a pipeline may
    snapshot saved values disjoint from these reservations. This does not
    order other streams, relax nested stages or permit overlapping writes.
    """
    if type(across_stages) is not bool:
        raise TypeError("across_stages must be a bool")
    return _torch_access(tensors, reads, writes, across_stages=across_stages)


@contextmanager
def _torch_access(tensors, reads, writes, *, saved_inputs=None, across_stages=False, caller=None):
    import torch

    prog, device, current, default = _streams()
    deferred = {}
    if not isinstance(reads, (tuple, list)) or not isinstance(writes, (tuple, list)):
        raise TypeError("Pass reads and writes as tuples or lists")
    if across_stages:
        reads, writes = tuple(reads), tuple(writes)
        if tensors or writes or not reads or not all(isinstance(item, _DeferredRead) for item in reads):
            raise TypeError("Use only deferred reads across stages")
    declared = bool(reads or writes)
    if declared:
        if tensors:
            raise TypeError("Use either positional tensors or declared reads and writes")
        reads, writes = tuple(reads), tuple(writes)
        sources = _resolve_arrays(reads, prog, device, torch, deferred)
        targets = _resolve_arrays(writes, prog, device, torch)
        resolved = sources + targets
        converted = sources is not reads or targets is not writes
    else:
        resolved = _resolve_arrays(tensors, prog, device, torch, deferred)
        converted = resolved is not tensors
    for tensor in resolved:
        if not isinstance(tensor, torch.Tensor) or tensor.device != device or tensor.layout != torch.strided:
            raise TypeError(f"Expected strided Torch tensors on {device}")
        if not declared and _torch_saved._external_writes:
            _torch_saved.check(_torch_saved.span(tensor), reader=True)

    if caller is not None:
        for value in resolved[saved_inputs:]:
            storage = value.untyped_storage()
            if not storage.resizable() and _native_exports.get(storage) != impl.runtime_generation():
                raise ValueError("Expected Torch storage or a current Forge CUDA export for backward")

    # record_stream itself can dispatch Python. Protect the last
    # declared operand before registering the first, through return.
    if not declared:
        guard = nullcontext()
    elif saved_inputs is None:
        guard = _torch_saved.external_access(sources, targets)
    else:
        # Forward packs already guard the saved prefix. Include it
        # when checking for an active writer or overlapping output.
        if not targets and not _torch_saved._external_writes:
            sources = sources[saved_inputs:]
        guard = _stage_guard(
            tuple(map(_torch_saved.span, sources)), tuple(map(_torch_saved.span, targets)), targets, "Backward"
        )
    with guard as spans:
        for tensor in resolved:
            tensor.record_stream(current)
            tensor.record_stream(default)
        order = _handoff(default, current)
        if caller is not None and caller != current and caller != default:
            order = _backward_order(order, caller, current)
        with _consume_deferred(order, deferred) if deferred else order:
            if declared and saved_inputs is None:
                with _torch_saved._ReadStage(sources, shared=spans if across_stages else None):
                    yield resolved if converted else None
            elif deferred:
                with _torch_saved._ReadStage(tuple(item.tensor for item in deferred)):
                    yield resolved
            else:
                yield resolved if converted else None


@contextmanager
def _backward_order(native, caller, current):
    # Enter both edges before consuming any deferred read. Both returns
    # still run inside the read guards if the callback or publication fails.
    with native, _handoff(caller, current):
        yield


def _call_backward(operation, caller, saved, reads):
    import torch

    declared = saved + reads
    with _torch_access((), declared, (), saved_inputs=len(saved), caller=caller) as resolved:
        if resolved is None:
            resolved = declared
        result = operation(*resolved[len(saved) :])
        values = _submission_outputs(result, resolved, caller.device, torch)
        if any(value.requires_grad for value in values):
            raise ValueError("Backward results must be detached")
        if caller != torch.cuda.current_stream():
            for value in values:
                value.record_stream(caller)
        return result


def _stage_guard(sources, targets, writes, disjoint):
    if disjoint and targets:
        # A late cotangent can alias an existing gradient even without
        # a live save. Validate before activating any queued input.
        occupied = list(sources)
        for tensor, bounds in zip(writes, targets):
            if not tensor.is_contiguous() and tensor.numel():
                _check_strided_write(tensor)
            if _torch_saved._overlaps(bounds, occupied):
                raise BufferError(f"{disjoint} writes must be disjoint from reads and each other")
            occupied.append(bounds)
    return _torch_saved.reserve_ranges(sources, targets)


@contextmanager
def _enter_writing_stage(order, tensors, stream, targets):
    # A plain pipeline stage can delegate the declared write to a
    # checked Graph. Keep callbacks out through admission, then let
    # the implementation in the body perform its own access checks.
    with ExitStack() as entered:
        with _torch_saved.reserve_ranges((), targets):
            for tensor in tensors:
                tensor.record_stream(stream)
            entered.enter_context(order)
        yield


@contextmanager
def _backward_access(tensors, writes, pipeline, saved_inputs):
    if pipeline is None:
        with _torch_access((), tensors, writes, saved_inputs=saved_inputs) as resolved:
            yield writes if resolved is None else resolved[len(tensors) :]
    else:
        with pipeline._access(tensors, writes, disjoint="Backward", saved_inputs=saved_inputs) as (_, _, resolved):
            yield writes if resolved is None else resolved[len(tensors) :]


def _snapshot_buffers(snapshot, prog, device, torch, *, allow_views=False):
    if isinstance(snapshot, (torch.Tensor, Ndarray, ExternalDenseView, _DeferredRead)):
        raise TypeError("Pass a sequence of snapshot buffers")
    # Selecting a queued input does not enter its read stage or cancel it.
    buffers = _resolve_arrays(tuple(snapshot), prog, device, torch, {} if allow_views else None)
    for tensor in buffers:
        if not isinstance(tensor, torch.Tensor) or tensor.device != device:
            raise TypeError(f"Expected snapshot buffers on {device}")
        if tensor.layout != torch.strided or tensor.is_nested:
            raise BufferError("Expected dense strided snapshot buffers")
        if not allow_views and not tensor.is_contiguous():
            raise BufferError("Expected compact snapshot buffers")
    # A caller may rebind its wrapper or finish a deferred read while the
    # policy is active. Pin the selected allocations only through forward.
    return tuple(tensor.detach() for tensor in buffers)


class _FinalResult:
    """One device handoff, independent of the retired owner's lifetime."""

    def __init__(self, stream, thread, generation):
        self._stream = stream.cuda_stream
        self._thread = thread
        self._generation = generation
        self._busy = False

    def _set_result(self, result, sources, device, torch):
        values = _submission_outputs(result, sources, device, torch)
        if any(value.requires_grad for value in values):
            raise ValueError("Final results must be detached")
        self._result, self._values = result, values

    @contextmanager
    def _handoff(self):
        # Admission may collect owners and invoke arbitrary cleanup code.
        # Reserve the result across that call, then commit only on success.
        if self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("Hand off a final result on its submitting thread and runtime")
        if self._event is None or self._busy:
            raise RuntimeError("Final result is already joined or adopted, or being joined or adopted")
        self._busy = True
        try:
            yield
            self._event = self._values = self._result = None
        finally:
            self._busy = False

    def join(self):
        """Order the current CUDA stream after production and return the result once.

        This does not wait on the host, drain cleanup or release the input
        loan. A failed handoff can be retried on the submitting thread.
        """
        with self._handoff():
            _, _, current, _ = _streams()
            if current.cuda_stream != self._stream:
                current.wait_event(self._event)
            for value in self._values:
                value.record_stream(current)
            return self._result


def _close_loans(loans):
    for loan in loans:
        loan.close()


class _BorrowedResult:
    """One publication, one cleanup slot, possibly several read tickets."""

    def __init__(self, worker, ready, loans, payload, fresh):
        self.worker = worker
        self.ready = ready
        self.loans = loans
        self.payload = payload
        self.fresh = fresh
        self.remaining = 1
        self.tails = None

    def share(self, guards):
        # The retirement callback owns the same loan list. Pinning the
        # companions through all readers also covers allocator lifetime.
        self.loans.extend(guards)
        self.fresh = ()
        self.tails = {}

    def prepare(self, current, *, ordered=False):
        for loan in self.loans:
            loan._resolve()
        if not ordered and self.worker != current.cuda_stream:
            current.wait_event(self.ready)
        for value in self.fresh:
            value.record_stream(current)

    def fence(self, current, marker):
        if self.tails is None:
            return (marker,)
        # A later prefix subsumes earlier reads on this stream alone.
        self.tails[current.cuda_stream] = marker
        return self.tails.values()


class _PreparedCommand:
    """Private state has a shorter lifetime than a shared input publication."""

    # A failed marker only has a whole-stream fallback. Prefer any
    # explicit completion prefix to waiting for unrelated later work.
    order = float("inf")

    def __init__(self, invoke=None):
        self.invoke = invoke
        self.tail = None


class _BorrowedReaders:
    """Independent reads of one batch, discovered during dispatch."""

    def __init__(self, queue, tickets, keys, groups):
        self._keys = dict(zip(tickets, keys))
        self._queue = queue
        self._groups = groups
        self._results = tuple(groups[key].payload for key in keys)
        self._ready = {}

    def _close(self):
        self._queue = self._keys = self._groups = self._results = None
        self._ready.clear()

    def on(self, stream=None):
        """Read on the given CUDA stream, or the current one at entry.

        A nested reader follows the original workers, not its parent.
        Do not use this to transfer intermediate results between readers.
        """
        return self._on(stream)

    def call(self, stream, operation):
        """Submit a read and publish fresh results using its completion event.

        The operation takes one argument per ticket, in order. Return
        detached Torch storage allocated on this reader stream, as for
        final_call. Join the returned ticket once on the actual consumer.
        """
        import torch

        if not callable(operation):
            raise TypeError("Expected a callable reader operation")
        with self._on(stream, publish=True) as (results, ticket):
            result = operation(*results)
            # Include unexposed parts of inputs and the worker's fresh
            # companions. Their original bindings remain private in loans.
            sources = tuple(loan._resolve() for group in self._groups.values() for loan in group.loans)
            ticket._set_result(result, sources, self._queue._device, torch)
        return ticket

    def submit_read(self, stream, operation, *tickets):
        """Run a bounded read of selected publications in this scope.

        Use tickets passed to readers() to select arguments in order.
        These selectors remain usable until scope exit, even on failure.
        As with call(), return fresh detached outputs. An interrupted
        operation can have submitted work. Only repeat safe operations.
        """
        queue = self._check_open()
        if not callable(operation):
            raise TypeError("Expected a callable reader operation")
        if not tickets or any(type(t) is not object or t not in self._keys for t in tickets):
            raise ValueError("Expected tickets from this reader scope")
        if len(set(tickets)) != len(tickets):
            raise ValueError("Duplicate reader ticket")
        keys = tuple(self._keys[t] for t in tickets)
        groups = {key: self._groups[key] for key in keys}
        inputs = tuple(groups[key].payload for key in keys)
        _, _, current, _ = _streams()
        return queue._dispatch(
            current if stream is None else stream, (), groups, None, _PreparedCommand(operation), inputs, scope=self
        )

    def prepare(self, stream, operation):
        """Build a one-shot call for later submission on this queue.

        As in call(), pass one borrowed result per argument. Return a
        zero-argument callable holding the command and its private buffers.
        Do not export or invoke it yourself. It must submit all reads on
        the selected stream and return independent detached Torch outputs.
        Submit or discard the opaque token after leaving readers().
        """
        if not callable(operation):
            raise TypeError("Expected a callable reader preparation")
        import torch

        command = _PreparedCommand()
        try:
            with self._on(stream, publish=True, preparing=True) as (results, ready):
                current = torch.cuda.current_stream()
                # The handoff may have admitted a nested call. Count this
                # builder from entry through completion recording.
                self._queue._make_command_room()
                commands = self._queue._commands.setdefault(next(iter(self._groups)), {})
                commands[command] = None
                try:
                    invoke = operation(*results)
                    if not callable(invoke):
                        raise TypeError("Reader preparation must return a callable")
                    command.invoke = invoke
                except BaseException:
                    del commands[command]
                    raise
        except BaseException:
            if command.invoke is not None:
                # Preparation succeeded but recording or restoring failed.
                # No token can be returned. Retain buffers until completion.
                command.tail = current
            raise
        return self._reserve(ready, command)

    def defer_call(self, operation):
        """Decide on a later read without binding data or submitting work now.

        The callback receives one result per ticket only on queue.submit().
        It follows the original workers, independently of other readers.
        Bind any mutable parameters and enqueue all reads in the callback.
        As for call(), return fresh detached outputs on the executing stream.
        """
        queue = self._check_open()
        if not callable(operation):
            raise TypeError("Expected a callable deferred reader")
        queue._make_command_room()
        command = _PreparedCommand(partial(operation, *self._results))
        queue._commands.setdefault(next(iter(self._groups)), {})[command] = None
        return self._reserve(None, command)

    def _reserve(self, ready, command):
        queue = self._queue
        token = object()
        queue._prepared[token] = self._groups, ready, command
        command.tail = None  # outstanding, even if preparation is complete
        for key, group in self._groups.items():
            group.remaining += 1
            queue._borrowed[key] = group
        return token

    def _check_open(self):
        queue = self._queue
        if queue is None or queue._thread != get_ident() or queue._generation != impl.runtime_generation():
            raise RuntimeError("Use readers inside their original scope, thread and runtime")
        return queue

    def _prepare(self, groups, stream):
        # Recheck versions for every visit. Extend readiness only when
        # all dependencies of this selection have been established.
        known = self._ready.setdefault(stream.cuda_stream, set())
        for key, group in groups.items():
            group.prepare(stream, ordered=key in known)
        known.update(groups)

    @contextmanager
    def _on(self, stream, *, publish=False, preparing=False):
        import torch

        queue = self._check_open()
        _, device, current, _ = _streams()
        if stream is None:
            stream = current
        if not isinstance(stream, torch.cuda.Stream) or stream.device != device:
            raise TypeError("Expected a CUDA stream on the Forge device")
        with torch.cuda.stream(stream) if current != stream else nullcontext():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("CUDA retirements do not support graph capture")
            if preparing:
                queue._make_command_room()
            self._prepare(self._groups, stream)
            ticket = _FinalResult(stream, queue._thread, queue._generation) if publish else None
            with queue._reader_scope(self._groups, stream, ticket):
                yield (self._results, ticket) if publish else self._results


class _CudaRetirements:
    """Host cleanup for independent owners after their last CUDA reads."""

    def __init__(self, limit, command_limit=None):
        if type(limit) is not int or limit < 1:
            raise ValueError("Retirement limit must be a positive integer")
        if command_limit is not None and (type(command_limit) is not int or command_limit < 1):
            raise ValueError("Command limit must be a positive integer or None")
        self._command_limit = command_limit
        self._command_waits = 0
        self._command_serial = 0
        _, self._device, _, self._default = _streams()
        self._generation = impl.runtime_generation()
        self._thread = get_ident()
        self._limit = limit
        self._pending = {}
        self._borrowed = {}
        self._tickets = {}
        self._prepared = {}
        self._commands = {}
        self._busy = False
        self._closed = False
        self._capacity_waits = 0
        self._drain_waits = 0

    @property
    def pending_commands(self):
        """Private calls still being built, reserved or awaiting collection."""
        return sum(map(len, self._commands.values()))

    @property
    def command_waits(self):
        """Host wait attempts made to admit a prepared or deferred call."""
        return self._command_waits

    @property
    def capacity_waits(self):
        """Event wait attempts made to admit another owner."""
        return self._capacity_waits

    @property
    def drain_waits(self):
        """Event wait attempts made by drain or scope exit."""
        return self._drain_waits

    @property
    def pending(self):
        """Number of accepted callbacks still awaiting completion."""
        return len(self._pending)

    @contextmanager
    def _operation(self):
        import torch

        if self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("CUDA retirements require the original thread and Forge runtime")
        if self._busy:
            raise RuntimeError("Cannot reenter a CUDA retirement queue")
        _, _, current, default = _streams()
        self._busy = True
        try:
            with torch.cuda.stream(default) if current != default else nullcontext():
                if current != default and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("CUDA retirements do not support graph capture")
                yield current
        finally:
            self._busy = False

    def _release(self, key, *, wait=False, capacity=False):
        if key in self._borrowed:
            if wait:
                raise RuntimeError("Consume, submit or discard borrowed results before draining the queue")
            return
        events, cleanup = self._pending[key]
        for event in events:
            if not event.query():
                if not wait:
                    return
                if capacity:
                    self._capacity_waits += 1
                else:
                    self._drain_waits += 1
                event.synchronize()
        # A failed event leaves the owner pending. A cleanup may already
        # have destroyed part of its state, so never invoke it twice.
        del self._pending[key]
        self._commands.pop(key, None)
        cleanup()

    def _collect(self):
        before = self.pending
        for key in tuple(self._pending):
            self._release(key)
        self._collect_commands()
        return before - self.pending

    def _command_marker(self, command, event):
        command.tail = event
        if self._command_limit is not None:
            # Reservation order can be the reverse of dispatch order.
            self._command_serial += 1
            command.order = self._command_serial

    def _collect_commands(self):
        # Never run input cleanups during reader dispatch. A sibling may
        # hold an input indefinitely even when this command is finished.
        candidate = None
        for commands in self._commands.values():
            for command in tuple(commands):
                if command.tail is None:
                    continue
                if command.tail.query():
                    del commands[command]
                elif candidate is None or command.order < candidate[1].order:
                    candidate = commands, command
        return candidate

    def _make_command_room(self):
        limit = self._command_limit
        if limit is None or self.pending_commands < limit:
            return
        _streams()  # defer_call can also enter here without a stream scope
        candidate = self._collect_commands()
        if self.pending_commands < limit:
            return
        if candidate is None:
            raise RuntimeError("Command limit full. Submit or discard outstanding calls before reserving more")
        commands, command = candidate
        self._command_waits += 1
        command.tail.synchronize()
        del commands[command]

    def collect(self):
        """Release completed commands and return the number of owners retired.

        This never waits. A command may release private buffers even if a
        sibling still holds the input and the return value is zero.
        """
        with self._operation():
            return self._collect()

    def drain(self):
        """Wait for recorded prefixes and run all cleanups, also on scope exit."""
        with self._operation():
            failures = []
            for key in tuple(self._pending):
                try:
                    self._release(key, wait=True)
                except BaseException as exc:
                    failures.append(exc)
            if failures:
                for other in failures[1:]:
                    if hasattr(failures[0], "add_note"):
                        failures[0].add_note(f"Additional CUDA retirement failure: {other!r}")
                raise failures[0]

    def _make_room(self, count=1):
        if self.pending + count <= self._limit:
            return
        # Open publications cannot be collected. Refuse an impossible
        # batch without running unrelated cleanups or waiting on events.
        if len(self._borrowed) + count > self._limit:
            raise RuntimeError("Queue full of borrowed results. Consume or discard before submitting")
        self._collect()
        if self.pending + count > self._limit:
            for key in tuple(self._pending):
                if key not in self._borrowed:
                    self._release(key, wait=True, capacity=True)
                    if self.pending + count <= self._limit:
                        break

    def final_read(self, stream, cleanup, *, reads):
        """Submit one final read on a worker and retire its independent owner.

        Yield detached aliases of ready CUDA tensors or dense Forge arrays.
        The worker waits for the entering and Forge default streams. Submit
        only reads of these inputs on the worker. No future use, including
        autograd or graph replay, is allowed. Consume any fresh output only
        after cleanup or a separate handoff.

        Successful exit transfers cleanup to this queue. Checked writes
        remain excluded until collection. On failure keep the owner. If a
        partial submission cannot be drained, retry queue.drain() before
        reuse. That retry releases the guards without invoking cleanup.
        """
        return self._final_read(stream, cleanup, reads)

    def final_call(self, stream, operation, *reads, cleanup):
        """Retire inputs as in final_read and return a ticket for fresh results.

        The operation receives read-only aliases on the worker. Return a
        fresh detached Torch CUDA tensor or a flat tuple with optional None
        entries. Use only worker allocations. Do not retain inputs or results.
        Call ticket.join() on the consuming stream or adopt_result(ticket)
        for read-only use, once on this thread before or after collection.
        """
        import torch

        if not callable(operation):
            raise TypeError("Expected a callable final operation")
        with self._final_read(stream, cleanup, reads, publish=True) as (inputs, ticket):
            # Check against the original allocations even if an operation
            # rebinds an input wrapper before returning.
            originals = tuple(value.detach() for value in inputs)
            ticket._set_result(operation(*inputs), originals, self._device, torch)
        return ticket

    def adopt_result(self, result):
        """Transfer one fresh final result into a read-only ticket.

        Use instead of join(). Reuse the producer event without routing
        through the current stream. The queue holds the storage in a new
        owner slot through the last reader, independently of input cleanup.
        On failure the result remains available. As for final_borrow,
        require untransformed views with version counters.
        """
        return self.adopt_results(result)[0]

    def adopt_results(self, *results):
        """Transfer fresh results together into ordered read-only tickets.

        Each result uses one owner slot and its own producer event. If
        admission fails, no new ticket is issued and none of the supplied
        results is spent. Earlier producers and cleanups are not undone.
        Pass distinct results and consume or discard every returned ticket.
        """
        import torch

        if not results or not all(isinstance(r, _FinalResult) for r in results):
            raise TypeError("Expected one or more fresh final results")
        if self._closed:
            raise RuntimeError("CUDA retirement queue is closed")
        if len(results) > self._limit:
            raise ValueError("Result batch exceeds the queue owner limit")

        keys = tuple(object() for _ in results)
        staged = []
        # Lock the entire batch before metadata checks or capacity
        # callbacks can reenter a later result. Commit only after the
        # receiving queue has restored the caller stream.
        with ExitStack() as transfers:
            for result in results:
                transfers.enter_context(result._handoff())
            try:
                with self._operation():
                    for result in results:
                        for value in result._values:
                            _check_deferred(value, self._device, torch, True)
                            _torch_saved.check(_torch_saved.span(value))
                        # Check siblings before reserving any of them.
                        # Repeated views within a single result are legal.
                        payload = result._result
                        if isinstance(payload, tuple):
                            payload = tuple(v.detach() if v is not None else None for v in payload)
                        else:
                            payload = payload.detach()
                        group = _BorrowedResult(result._stream, result._event, [], payload, ())
                        staged.append(group)
                        for value in result._values:
                            group.loans.append(_DeferredRead(value.detach()))
                    self._make_room(len(results))
                    for key, group in zip(keys, staged):
                        self._pending[key] = (group.ready,), partial(_close_loans, group.loans)
                        self._borrowed[key] = group
                        self._tickets[key] = key
            except BaseException:
                for key, group in zip(keys, staged):
                    self._tickets.pop(key, None)
                    self._borrowed.pop(key, None)
                    self._pending.pop(key, None)
                    _close_loans(group.loans)
                # A retained traceback must not pin staged views after
                # the caller retries and retires the original results.
                staged.clear()
                group = payload = value = None
                raise
        return keys

    def final_borrow(self, stream, operation, *reads, cleanup):
        """Retire inputs only after a later consumer of their views.

        Submit as in final_call, but return at least one detached view
        covered by a declared input. Fresh worker results and None may
        accompany it. Do not retain inputs or outputs outside the operation.
        Pass the opaque ticket to consume() or discard() on this queue.
        """
        import torch

        if not callable(operation):
            raise TypeError("Expected a callable final operation")
        with self._final_read(stream, cleanup, reads, borrow=True) as (inputs, key, loans):
            sources = tuple(value.detach() for value in inputs)
            result = operation(*inputs)
            multiple = isinstance(result, tuple)
            outputs = result if multiple else (result,)
            views, fresh = [], []
            borrowed = False
            for value in outputs:
                if value is None:
                    views.append(None)
                    continue
                _check_deferred(value, self._device, torch, True)
                if value.numel() and any(_covers_result(source, value) for source in sources):
                    borrowed = True
                else:
                    _submission_outputs(value, sources, self._device, torch)
                    fresh.append(value)
                views.append(value.detach())
            if not borrowed:
                raise ValueError("Return a nonempty input view or use final_call for fresh results")
            for loan in loans:
                loan._resolve()
            payload = tuple(views) if multiple else views[0]
        (ready,), _ = self._pending[key]
        self._borrowed[key] = _BorrowedResult(stream.cuda_stream, ready, loans, payload, fresh)
        self._tickets[key] = key
        return key

    def _check_tickets(self, tickets, *, allow_prepared=False):
        if not tickets or any(
            type(key) is not object or (key not in self._tickets and not (allow_prepared and key in self._prepared))
            for key in tickets
        ):
            raise ValueError("Expected outstanding borrowed tickets from this queue")
        if len(set(tickets)) != len(tickets):
            raise ValueError("Duplicate borrowed ticket")

    def _share(self, groups):
        # A worker allocation becomes shared too. A checked Forge
        # write need not change a Torch version counter. Reserve every
        # such span before publishing any additional ticket.
        guards = {}
        try:
            for key, group in groups.items():
                if group.tails is None:
                    guards[key] = []
                    for value in group.fresh:
                        guards[key].append(_DeferredRead(value.detach()))
        except BaseException:
            for loans in guards.values():
                for loan in loans:
                    loan.close()
            raise
        for key, loans in guards.items():
            self._borrowed[key].share(loans)

    def fork(self, *tickets):
        """Return one additional independent read ticket per outstanding ticket.

        The original tickets stay valid. Fork before exposing the results.
        Each reader chooses its stream on consume entry. All readers of a
        publication share one queue slot. Consume or discard every ticket.
        """
        with self._operation():
            self._check_tickets(tickets)
            keys = tuple(self._tickets[t] for t in tickets)
            copies = tuple(object() for _ in tickets)
            self._share({key: self._borrowed[key] for key in keys})
            for key, copy in zip(keys, copies):
                self._borrowed[key].remaining += 1
                self._tickets[copy] = key
            return copies

    def _spend(self, tickets, *, submitting=False):
        for ticket in tickets:
            if ticket in self._prepared:
                groups, ready, command = self._prepared.pop(ticket)
                if not submitting:
                    if ready is None:
                        del self._commands[next(iter(groups))][command]
                    else:
                        self._command_marker(command, ready._event)
                keys = groups.keys()
            else:
                keys = (self._tickets.pop(ticket),)
            for key in keys:
                group = self._borrowed[key]
                group.remaining -= 1
                if not group.remaining:
                    del self._borrowed[key]

    def discard(self, *tickets):
        """Cancel unused reads or prepared calls, retaining submitted work."""
        with self._operation():
            self._check_tickets(tickets, allow_prepared=True)
            self._spend(tickets)

    def submit(self, token, *, stream=None):
        """Submit one prepared or deferred call and return a fresh-result ticket.

        Wait for preparation if present, otherwise just the original workers.
        Before command entry retry or discard is allowed. Entry spends the
        token even on partial submission. Join the result once.
        """
        with self._operation() as current:
            if type(token) is not object or token not in self._prepared:
                raise ValueError("Expected an outstanding prepared call from this queue")
            groups, ready, command = self._prepared[token]
            return self._dispatch(current if stream is None else stream, (token,), groups, ready, command)

    def submit_read(self, stream, operation, *tickets):
        """Spend outstanding read tickets directly on one bounded command.

        Pass the original publications in ticket order, just like readers.call.
        Use None for the current stream. Only producer dependencies are
        inherited. Return fresh detached outputs and join the result once.
        Unlike entering readers(), admission and handoff failures leave the
        original tickets available for retry or discard. Once the callback
        starts, even partial failure spends them. Siblings remain independent.
        """
        if not callable(operation):
            raise TypeError("Expected a callable reader operation")
        with self._operation() as current:
            self._check_tickets(tickets)
            keys = tuple(self._tickets[t] for t in tickets)
            groups = {key: self._borrowed[key] for key in keys}
            inputs = tuple(groups[key].payload for key in keys)
            return self._dispatch(
                current if stream is None else stream, tickets, groups, None, _PreparedCommand(operation), inputs
            )

    def _dispatch(self, stream, tickets, groups, ready, command, inputs=(), *, scope=None):
        import torch

        if not isinstance(stream, torch.cuda.Stream) or stream.device != self._device:
            raise TypeError("Expected a CUDA stream on the Forge device")
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("CUDA retirements do not support graph capture")
            # A direct call has at least one publication and no earlier
            # reservation. Prepared and deferred calls already hold a slot.
            if inputs:
                self._make_command_room()
                if scope is None:
                    self._share(groups)
            if ready is not None and stream.cuda_stream != ready._stream:
                stream.wait_event(ready._event)
            if scope is None:
                for group in groups.values():
                    group.prepare(stream, ordered=ready is not None)
            else:
                scope._prepare(groups, stream)
                # A wait or metadata check can reenter this scope.
                self._make_command_room()
            ticket = _FinalResult(stream, self._thread, self._generation)
            with self._reader_scope(groups, stream, ticket, command):
                if inputs:
                    self._commands.setdefault(next(iter(groups)), {})[command] = None
                self._spend(tickets, submitting=True)
                result = command.invoke(*inputs)
                # A closure may also see unselected siblings through on().
                owners = groups if scope is None else scope._groups
                sources = tuple(loan._resolve() for group in owners.values() for loan in group.loans)
                ticket._set_result(result, sources, self._device, torch)
            return ticket

    @contextmanager
    def consume(self, *tickets):
        """Expose borrowed results for one read-only batch on the current stream.

        Yield a tuple in ticket order. Do not retain, mutate or save the
        views, or enqueue work that does not return to this stream.
        Before entry a failed handoff can be retried. Once entered, even
        partial submission spends these tickets. Other readers remain live.
        """
        import torch

        with self._operation() as current:
            self._check_tickets(tickets)
            with torch.cuda.stream(current):
                keys = tuple(self._tickets[t] for t in tickets)
                groups = {key: self._borrowed[key] for key in keys}
                for group in groups.values():
                    group.prepare(current)
                results = tuple(groups[key].payload for key in keys)

                with self._reader_scope(groups, current):
                    self._spend(tickets)
                    yield results

    @contextmanager
    def _reader_scope(self, groups, current, ticket=None, command=None):
        def fence(marker):
            # While the callback is running its command slot is still
            # open. A nested dispatcher must not collect a partial prefix.
            for key, group in groups.items():
                self._pending[key] = group.fence(current, marker), self._pending[key][1]

        def finish():
            try:
                marker = current.record_event()
            except BaseException:
                # A nested read may have recorded an earlier prefix on the
                # very same stream. Cover the outer tail on failure, too.
                if command is not None:
                    command.tail = current
                fence(current)
                raise
            fence(marker)
            if command is not None:
                self._command_marker(command, marker)
            if ticket is not None:
                ticket._event = marker

        fence(current)
        try:
            yield
        except BaseException as error:
            try:
                finish()
            except BaseException as marker_error:
                raise error from marker_error
            raise
        else:
            finish()

    @contextmanager
    def readers(self, *tickets):
        """Spend tickets on entry for a dynamically chosen set of readers.

        Use `with readers.on(stream) as results` for each read-only use of
        the same batch, including nested calls. Each reader must finish
        submitting inside its own scope. No calls to this queue until the
        outer scope exits. With no readers this discards the tickets.
        """
        import torch

        with self._operation() as current:
            self._check_tickets(tickets)
            keys = tuple(self._tickets[t] for t in tickets)
            groups = {key: self._borrowed[key] for key in keys}
            with torch.cuda.stream(current):
                self._share(groups)
                readers = _BorrowedReaders(self, tickets, keys, groups)
                self._spend(tickets)
                try:
                    yield readers
                finally:
                    readers._close()

    @contextmanager
    def _final_read(self, stream, cleanup, reads, *, publish=False, borrow=False):
        import torch

        if not callable(cleanup):
            raise TypeError("Expected a callable CUDA cleanup")
        if not isinstance(reads, (tuple, list)) or not reads:
            raise TypeError("Pass a nonempty tuple or list of final reads")
        if self._closed:
            raise RuntimeError("CUDA retirement queue is closed")

        loans = []
        key = object()

        release = partial(_close_loans, loans)

        def retire():
            release()
            cleanup()

        started = False
        try:
            with self._operation() as current:
                if not isinstance(stream, torch.cuda.Stream) or stream.device != self._device:
                    raise TypeError("Expected a CUDA stream on the Forge device")
                prog = impl.get_runtime().prog
                values = _resolve_arrays(tuple(reads), prog, self._device, torch)
                for value in values:
                    _check_deferred(value, self._device, torch, True)
                    storage = value.untyped_storage()
                    if not storage.resizable() and _native_exports.get(storage) != self._generation:
                        raise ValueError("Expected Torch storage or a current Forge CUDA export")
                    # Retirement is stronger than reading. An outstanding
                    # save or another loan may still need this workspace.
                    _torch_saved.check(_torch_saved.span(value))
                for value in values:
                    loans.append(_DeferredRead(value.detach()))
                self._make_room()
                with torch.cuda.stream(stream):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("CUDA retirements do not support graph capture")
                    if stream != self._default:
                        stream.wait_stream(self._default)
                    if current != self._default and current != stream:
                        stream.wait_stream(current)
                    # Keep the original bindings private even if an exposed
                    # wrapper is dropped or rebound. The loans pin storage
                    # until completion without an allocator handoff.
                    inputs = tuple(loan._resolve().detach() for loan in loans)
                    if publish:
                        ticket = _FinalResult(stream, self._thread, self._generation)
                    with _torch_saved._ReadStage(inputs):
                        started = True
                        if borrow:
                            yield inputs, key, loans
                        else:
                            yield (inputs, ticket) if publish else inputs
                    event = stream.record_event()
                    if publish:
                        ticket._event = event
            self._pending[key] = (event,), retire
        except BaseException as error:
            if started:
                try:
                    stream.synchronize()
                except BaseException as wait_error:
                    # There may be no usable event. A stream also supports
                    # query/synchronize. Keep storage and its owner through
                    # recovery without taking over the caller's cleanup.
                    def cancel(owner=cleanup):
                        release()

                    self._pending[key] = (stream,), cancel
                    raise error from wait_error
            release()
            raise

    def defer(self, cleanup, *, streams=()):
        """Accept a no-argument cleanup after all uses have been submitted.

        Covers the current stream, the Forge default stream and the listed
        additional streams. Keep ownership until this returns successfully.
        If full, poll first, then wait for the oldest entry only if needed.
        """
        import torch

        if not callable(cleanup):
            raise TypeError("Expected a callable CUDA cleanup")
        if not isinstance(streams, (tuple, list)):
            raise TypeError("Pass extra CUDA streams as a tuple or list")
        if self._closed:
            raise RuntimeError("CUDA retirement queue is closed")
        with self._operation() as current:
            unique = {}
            for stream in (self._default, current, *streams):
                if not isinstance(stream, torch.cuda.Stream) or stream.device != self._device:
                    raise TypeError("Expected CUDA streams on the Forge device")
                unique[stream.cuda_stream] = stream
            events = []
            for stream in unique.values():
                with torch.cuda.stream(stream) if stream != self._default else nullcontext():
                    if stream != self._default and torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("CUDA retirements do not support graph capture")
                    events.append(stream.record_event())
            self._make_room()
        self._pending[object()] = events, cleanup


@contextmanager
def torch_cuda_retirements(*, limit=8, command_limit=None):
    """Bound deferred host cleanup of independent CUDA workspaces.

    Use final_read() to order and protect a last worker read, or
    submit every last use before calling defer(). Pass a bound method or
    closure that owns the retired state. Callbacks run on the submitting
    thread with the Forge default stream current, possibly out of order.
    Never use this as a substitute for releasing graph references, holding
    saved values for backward, or declaring dependencies before reuse.

    limit bounds input owners. Independently, command_limit can bound
    submit_read, prepare and defer_call operations, including builders
    and unsubmitted calls.
    At capacity, poll private completions and if needed wait for one spent
    command. If all are unsubmitted, refuse before invoking a new builder.
    The default imposes no command limit. This is not a byte limit.

    Each open final_borrow or adopted result holds one owner slot.
    Outstanding calls also keep their input owners live.
    Consume, submit or discard them before drain. Exit discards unused
    tickets and unsubmitted commands and drains accepted callbacks even
    on error. Failed event checks keep the owner pending
    for a drain retry. Cleanup failures propagate once.
    """
    queue = _CudaRetirements(limit, command_limit)
    try:
        yield queue
    finally:
        queue._closed = True
        # Discard unused tickets, retaining all submitted reader fences.
        queue._tickets.clear()
        queue._spend(tuple(queue._prepared))
        queue._borrowed.clear()
        if queue.pending:
            queue.drain()


class _WorkspaceAnchor(bytearray):
    """One byte of host storage. Its buffer owner holds the opaque lease."""


class _SavedWorkspace:
    def __init__(self, anchor, marker):
        self._anchor = ref(anchor)
        self._address = marker.data_ptr()
        self._generation = impl.runtime_generation()

    def unpack(self, ctx):
        """Return (workspace, saved_tensors) during this function's backward."""
        workspace, saved, _ = self._unpack(ctx)
        return workspace, saved

    def _unpack(self, ctx):
        import torch

        if self._generation != impl.runtime_generation():
            raise RuntimeError("Saved workspace belongs to another Forge runtime")
        _streams()
        # Always go through Torch, including on retained backward. This checks
        # input versions and rejects a second backward after graph release.
        saved = ctx.saved_tensors
        anchor = self._anchor()
        marker = saved[-1] if saved else None
        if (
            anchor is None
            or not isinstance(marker, torch.Tensor)
            or marker.device.type != "cpu"
            or marker.dtype != torch.uint8
            or marker.shape != (1,)
            or marker.data_ptr() != self._address
        ):
            raise RuntimeError("Saved workspace requires the original context and storage-preserving CPU save hooks")
        fixed = anchor.fixed
        if fixed is not None:
            error = _torch_saved._workspace_error((fixed,))
            if error:
                del anchor, fixed, saved, marker
                raise RuntimeError(error)
        return anchor.workspace, saved[:-1], fixed

    def call(self, ctx, operation, *gradients, on_error=None):
        """Submit operation(workspace, saved, *gradients) in a custom backward.

        Use only the supplied saved tuple for values subject to replacement.
        Never retain a second reference to those inputs in the workspace.
        Each call unpacks again, reserves the saves and incoming gradients as
        torch_cuda_call reads, and requires fresh Torch results. None entries
        are preserved. This does not create snapshots or protect hidden reads.

        After successful unpack, any submission failure invokes on_error
        with the workspace if supplied. Mark it unfit for reuse, do not
        release it here: the graph may still retain it for a retry.
        """
        if not callable(operation) or (on_error is not None and not callable(on_error)):
            raise TypeError("Expected a callable workspace operation and optional error handler")
        workspace, saved, fixed = self._unpack(ctx)
        reads = saved + gradients
        if fixed is not None:
            reads += fixed.tensors
        try:
            return torch_cuda_call(lambda: operation(workspace, saved, *gradients), reads=reads)
        except BaseException as error:
            if on_error is not None:
                try:
                    on_error(workspace)
                except BaseException as cleanup:
                    raise error from cleanup
            raise
        finally:
            # A retained exception must not pin the reservation after a
            # successful retry has released the marker.
            del fixed


def torch_cuda_save_workspace(ctx, workspace, *tensors, prepare_backward=False, fixed_reads=()):
    """Save an opaque workspace lease alongside a custom Function's tensors.

    In eager forward assign the returned handle to ctx instead of calling
    save_for_backward separately. In backward use handle.call(ctx, op,
    *gradients) for a mixed submission or handle.unpack(ctx) directly. The
    handle is weak: a retained graph keeps the lease, while releasing the
    saves can return it even if the output tensor is still alive.

    If the first Forge kernel might run on an autograd worker, opt into
    prepare_backward on the thread that initialized Forge. This finalizes
    pending field layouts as a first launch would, without compiling or
    launching the adjoint. Finish field declarations first and keep them
    unchanged until backward.

    Use fixed_reads for read-only CUDA tensors the workspace must keep
    at their original addresses. Checked writes are excluded while the
    CPU marker lives. Unpack checks their versions and call includes
    them in the read set, without appending them to the saved tuple.
    Keep the bindings stable. Snapshots cannot redirect these aliases.

    The lease must not reference this graph or its outputs. Save tensors
    explicitly for version checks. Use ordinary saves or hooks preserving
    the one-byte CPU marker's storage (including Forge save hooks). Keep
    workspace reads ordered with subsequent reuse, including on failure.
    The marker lifetime is not a CUDA completion signal.
    """
    import torch

    _, device, current, _ = _streams()
    if not isinstance(ctx, torch.autograd.function.FunctionCtx):
        raise TypeError("Expected a Torch autograd Function context")
    if workspace is None or isinstance(workspace, torch.Tensor):
        raise TypeError("Pass a non-tensor workspace and save tensors separately")
    for tensor in tensors:
        if tensor is not None and (not isinstance(tensor, torch.Tensor) or tensor.device != device):
            raise TypeError(f"Expected saved tensors on {device} or None")
    if type(prepare_backward) is not bool:
        raise TypeError("prepare_backward must be a bool")
    if not isinstance(fixed_reads, (tuple, list)):
        raise TypeError("Pass fixed_reads as a tuple or list")
    if fixed_reads:
        fixed_reads = tuple(fixed_reads)
        for value in fixed_reads:
            if not isinstance(value, torch.Tensor) or value.device != device:
                raise TypeError(f"Expected fixed workspace tensors on {device}")
            if value.layout != torch.strided or value.is_nested or value.is_inference():
                raise BufferError("Expected strided fixed inputs with version counters")
            storage = value.untyped_storage()
            if not storage.resizable() and _native_exports.get(storage) != impl.runtime_generation():
                raise ValueError("Expected Torch storage or a current Forge CUDA export in fixed_reads")
    if prepare_backward:
        # The LLVM root module must be built on the runtime owner thread.
        # A pure Torch forward may have never launched a Forge kernel.
        impl.get_runtime().materialize()
    # frombuffer keeps its Python buffer owner alive through detach and
    # repacking. Tensor attributes would be lost on such wrappers. Do not
    # keep the marker or owner on ctx: ctx can outlive the final backward.
    anchor = _WorkspaceAnchor(1)
    anchor.workspace = workspace
    anchor.fixed = (
        _torch_saved.fixed_workspace(fixed_reads, impl.runtime_generation(), device, current.cuda_stream)
        if fixed_reads
        else None
    )
    marker = torch.frombuffer(anchor, dtype=torch.uint8)
    ctx.save_for_backward(*tensors, marker)
    return _SavedWorkspace(anchor, marker)


@contextmanager
def torch_cuda_saved_values(*, snapshot=()):
    """Protect actual Torch saves against Forge writes until autograd releases them.

    Wrap forward, not backward. No copies unless a saved value overlaps a
    buffer explicitly listed in snapshot. The yielded counts cover CUDA
    saves only. This uses Torch saved-tensor hooks and does not order streams.
    Snapshots cannot redirect aliases kept separately by a custom backward.
    For early reuse in that case, pass a differentiable clone into the op.
    """
    import torch

    prog, device, _, _ = _streams()
    buffers = _snapshot_buffers(snapshot, prog, device, torch)
    saves = _torch_saved.SavedValues(device, tuple(map(_torch_saved.span, buffers)))
    with torch.autograd.graph.saved_tensors_hooks(saves._pack, _torch_saved._Packed.unpack):
        yield saves


@contextmanager
def torch_cuda_saved_group(*, protect=False, snapshot=()):
    """Collect CUDA saves across modules on one thread and CUDA stream.

    By default only nested Forge save hooks participate. Set protect=True
    to install a hook for ordinary Torch operations in this scope as well.
    An explicit snapshot selection applies to every participating save,
    including those in nested modules. Each overlapping save is copied
    once, even when several scopes request it. Strided ranges include gaps.
    Selecting a deferred read leaves the actual handoff to its consumer.

    With protect=True, torch_cuda_workers(saves=group) can also collect
    joined worker forwards. Other stream switches remain unsupported.
    Use the group's consume() on the collecting stream or call_backward()
    to request fresh gradients from another stream on the same thread.
    Keep separate workspace aliases stable through their last use, even
    when a hook takes a snapshot of the same bytes. A fixed_reads declaration
    on a saved workspace disallows overlapping group snapshots. Use group.workspace()
    for declared inputs with the lifetime of the enclosed CUDA saves.
    """
    import torch

    if type(protect) is not bool:
        raise TypeError("protect must be a bool")
    prog, device, current, _ = _streams()
    targets = ()
    if not isinstance(snapshot, tuple) or snapshot:
        buffers = _snapshot_buffers(snapshot, prog, device, torch, allow_views=True)
        targets = tuple(map(_torch_saved.span, buffers))
    with _torch_saved.collect(device, current, targets, protect=protect) as group:
        if protect:
            with torch.autograd.graph.saved_tensors_hooks(group._pack, _torch_saved._Packed.unpack):
                yield group
        else:
            yield group


def _plan_input_copies(bindings, noncompact, compiled, default, torch, ranges, scratch):
    """Validate original byte ranges before substituting private compact buffers."""
    prog = impl.get_runtime().prog
    writes = []
    sources = {}
    for slot, value, shape in bindings:
        reader = _torch_saved.read_only(prog, compiled, slot)
        if slot in noncompact:
            if not reader:
                raise BufferError(f"Cannot pack CUDA argument {slot} without proof that it is read-only")
            sources[id(value)] = value
        elif not reader:
            if shape is None:
                ptr, size = _ti_core._cuda_ndarray_span(value._runtime_prog, value.arr)
                if size:
                    writes.append((ptr, ptr + size))
            elif value.nbytes:
                writes.append(_torch_saved.span(value))

    for source in sources.values():
        bounds = _torch_saved.span(source)
        if _torch_saved._overlaps(bounds, writes):
            raise BufferError("Packed CUDA input overlaps a possible write in the same kernel")
        if _torch_saved._external_writes:
            _torch_saved.check(bounds, reader=True)
        if ranges is not None:
            ranges.append((*bounds, False))

    # Allocate on the consuming stream. Populate only after the stage waits
    # and any earlier commands in this batch have executed. Never cache data
    # across commands, even when the source wrapper and address are unchanged.
    # All kernels and copies execute in order on the same default stream.
    # Reuse capacity within this batch, never between simultaneous inputs.
    copies = {}
    used = {}
    for key, src in sources.items():
        layout = (src.dtype, src.shape)
        index = used.get(layout, 0)
        used[layout] = index + 1
        buffers = scratch.setdefault(layout, [])
        if index == len(buffers):
            with torch.cuda.stream(default):
                buffers.append(torch.empty(src.shape, dtype=src.dtype, device=src.device))
        copies[key] = (src, buffers[index])
    for i, (slot, value, shape) in enumerate(bindings):
        if slot in noncompact:
            bindings[i] = (slot, copies[id(value)][1], shape)
    return tuple(copies.values())


def _record_batch_use(value, default, registered):
    # The materialized commands and resolved deferred reads keep every
    # wrapper alive through submission. Never reuse a decision across
    # batches, and never skip slot-specific layout or access checks.
    if registered is not None:
        key = id(value)
        if key in registered:
            return
        registered.add(key)
    value.record_stream(default)


class _Layout:
    """Per-Kernel, cleared on reset. Never cache pointers or launch contexts."""

    def __init__(self, kernel):
        self.arrays = []
        self.scalars = []
        self.templates = []
        self.keys = {}
        # Last native element type and logical rank per argument. A
        # DataType is immutable and owns no user allocation. Keep the
        # mapper conversion on misses, including unhashable types.
        self.native_keys = [None] * len(kernel.arguments)
        for index, param in enumerate(kernel.arguments):
            anno = param.annotation
            slot = (index - len(self.templates),)
            if isinstance(anno, template):
                self.templates.append(index)
            elif isinstance(anno, ndarray_type.NdarrayType):
                if anno.needs_grad:
                    raise TypeError("Torch borrowing cannot bind Forge gradient arrays")
                dims = anno.dtype.ndim if isinstance(anno.dtype, MatrixType) else 0
                self.arrays.append((index, slot, dims))
            elif id(anno) in primitive_types.real_type_ids:
                self.scalars.append((index, slot, "real"))
            elif id(anno) in primitive_types.integer_type_ids:
                self.scalars.append((index, slot, "signed" if is_signed(anno) else "unsigned"))
            else:
                raise TypeError(f"Unsupported Torch batch parameter {param.name}")

        factory = getattr(_ti_core, "_TorchCudaArrayLayout", None)
        self.borrowed = factory([slot[0] for _, slot, _ in self.arrays]) if factory and self.arrays else None
        self.bind = getattr(self.borrowed, "bind", None)
        self.bind_mixed = getattr(self.borrowed, "bind_mixed", None)

    def prepare(self, kernel, args, device, default, torch, ranges, scratch, deferred, registered):
        if len(args) != len(kernel.arguments):
            raise TypeError(f"Expected {len(kernel.arguments)} arguments, got {len(args)}")
        signature = []
        for index in self.templates:
            value = args[index]
            # Match immutable compile-time selectors without retaining
            # arbitrary objects, storage or user-defined equality methods.
            if type(value) not in (bool, int, float, str):
                raise TypeError("Torch batches require bool, int, float or str template values")
            signature.append(kernel.mapper._make_cache_key(value))
        bindings = []
        noncompact = None
        reserved = None
        bind = self.bind
        for index, slot, dims in self.arrays:
            value = args[index]
            if isinstance(value, _DeferredRead):
                if reserved is None:
                    reserved = []
                reserved.append(slot)
                resolved = value._resolve()
                deferred.setdefault(value, resolved)
                value = resolved
            if isinstance(value, torch.Tensor):
                if value.device != device:
                    raise ValueError(f"Argument {index} must be on {device}")
                if value.layout != torch.strided or value.is_conj() or value.is_neg():
                    raise BufferError(f"Argument {index} must be a compact, untransformed Torch tensor")
                if not value.is_contiguous():
                    if scratch is None:
                        raise BufferError(f"Argument {index} must be a compact, untransformed Torch tensor")
                    if noncompact is None:
                        noncompact = set()
                    noncompact.add(slot)
                if value.requires_grad and torch.is_grad_enabled():
                    raise ValueError("Use detached tensors or torch.no_grad() for manual Torch kernels")
                shape = value.shape
                rank = len(shape) - dims
                signature.append((value.dtype, rank, shape[rank:]))
                bindings.append((slot, value, shape[:rank]))
                _record_batch_use(value, default, registered)
            elif isinstance(value, _DENSE_ARRAYS):
                bind = self.bind_mixed
                _check_dense(value)
                element, rank = value.element_type, len(value.shape)
                cached = self.native_keys[index]
                if cached is not None and cached[0] is element and cached[1] == rank:
                    signature.append(cached[2])
                else:
                    key = (kernel.mapper._make_cache_key(element), rank)
                    if type(element) is _ti_core.DataType:
                        self.native_keys[index] = (element, rank, key)
                    signature.append(key)
                bindings.append((slot, value, None))
            else:
                raise TypeError(f"Expected a Torch tensor or Forge ndarray at argument {index}")

        signature = tuple(signature)
        compiled = kernel.compiled_kernels.get(self.keys.get(signature))
        if compiled is None:
            # Compilation may retain its exemplars. A meta tensor provides
            # the same shape/type checks without pinning any training storage.
            examples = list(args)
            for (index, _, _), (_, value, _) in zip(self.arrays, bindings):
                if isinstance(value, torch.Tensor):
                    examples[index] = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta")
            key = kernel.ensure_compiled(*examples)
            compiled = kernel.compiled_kernels[key]
            if len(self.keys) >= 8:
                self.keys.clear()
            self.keys[signature] = key
        if kernel.has_print:
            raise TypeError("Torch batches require kernels without print")
        if reserved:
            # An empty range has no overlap and packing replaces the pointer.
            # Require proof for each original argument even in these cases.
            prog = impl.get_runtime().prog
            for slot in reserved:
                if not _torch_saved.read_only(prog, compiled, slot):
                    raise BufferError(f"Deferred CUDA argument {slot} must be proven read-only")
        copies = ()
        if noncompact:
            copies = _plan_input_copies(bindings, noncompact, compiled, default, torch, ranges, scratch)
        context = self._bind(compiled, bindings, ranges, noncompact, bind)
        for index, slot, kind in self.scalars:
            value = args[index]
            if kind == "real" and isinstance(value, (int, float)):
                context.set_arg_float(slot, float(value))
            elif kind == "signed" and isinstance(value, int):
                context.set_arg_int(slot, value)
            elif kind == "unsigned" and isinstance(value, int):
                context.set_arg_uint(slot, value)
            else:
                raise TypeError(f"Invalid {kind} scalar at argument {index}")
        return compiled, context, copies

    @staticmethod
    def _bind(compiled, bindings, ranges, noncompact, bind):
        # Cache only the final compact layout, never addresses or access
        # decisions. Pipeline ranges still describe the original operands.
        prog = impl.get_runtime().prog
        if bind is None:
            context = compiled.make_launch_context()
        else:
            arrays = []
        for slot, value, shape in bindings:
            if shape is None:
                _torch_saved.check_array(value, compiled, slot)
                if bind is None:
                    context.set_arg_ndarray(slot, value.arr)
                else:
                    arrays.append(value.arr)
                if ranges is None:
                    continue
                ptr, size = _ti_core._cuda_ndarray_span(value._runtime_prog, value.arr)
            else:
                ptr, size = value.data_ptr(), value.nbytes
                if _torch_saved._live:
                    _torch_saved.check((ptr, ptr + size), prog, compiled, slot)
                if bind is None:
                    context._set_arg_cuda_array(slot, ptr, size, shape)
                else:
                    arrays.append((ptr, size, shape))
            if ranges is not None and size and not (noncompact and slot in noncompact):
                # A pending backward and a proven reader may run together.
                # Opaque arguments still conflict with every prior use.
                write = not _torch_saved.read_only(prog, compiled, slot)
                ranges.append((ptr, ptr + size, write))
        return context if bind is None else bind(compiled, arrays)


def torch_cuda_zero(*targets):
    """Clear detached Torch and dense Forge CUDA buffers in one handoff.

    Use (torch_cuda_zero, targets) as a command in launch_torch_batch
    or a pipeline batch to place the clear between kernels. Requires the
    same device, ownership and ordering as an ordinary batch. No copies.
    """
    return launch_torch_batch([(torch_cuda_zero, targets)])


def _prepare_zero(targets, prog, device, default, torch, ranges, registered):
    """Prepare every destination before the first write, including mixed batches."""
    native, tensors = [], []
    for target in targets:
        if isinstance(target, _DENSE_ARRAYS):
            _check_dense(target)
            base = getattr(target, "_torch_cuda_export", None)
            if base is None:
                native.append(target)
                if ranges is not None:
                    ptr, size = _ti_core._cuda_ndarray_span(prog, target.arr)
                    if size:
                        ranges.append((ptr, ptr + size, True))
                continue
            # Update the canonical Torch version even for a native argument.
            tensors.append(base)
        else:
            _check_deferred(target, device, torch, True)
            if not target.is_contiguous():
                _check_strided_write(target)
            storage = target.untyped_storage()
            if storage.resizable():
                _record_batch_use(target, default, registered)
            elif _native_exports.get(storage) != impl.runtime_generation():
                raise ValueError("Zero targets require Torch storage or a current Forge CUDA export")
            tensors.append(target.detach())
        if ranges is not None and tensors[-1].numel():
            ranges.append((*_torch_saved.span(tensors[-1]), True))
    return native, tensors


def _check_native_zero(array):
    array._check_runtime()
    if getattr(array, "_torch_cuda_export", None) is not None:
        raise RuntimeError("CUDA zero target was exported during submission")


def _check_zero(native, tensors):
    for array in native:
        _check_native_zero(array)
    if _torch_saved._live:
        for tensor in tensors:
            _torch_saved.check(_torch_saved.span(tensor))


def launch_torch_batch(commands, *, pack_inputs=False):
    """Submit (kernel, positional_args) pairs as one CUDA borrow.

    Only ordinary void kernels with Torch-allocated CUDA tensors, dense
    Forge ndarrays and scalar parameters are supported. No implicit
    differentiation or CUDA Graph capture. Torch callers provide ready
    inputs on their current stream and may consume results there.

    By default require compact tensors, never copy and return None.
    With pack_inputs=True, copy noncompact, proven read-only tensors
    immediately before their kernel and return the total bytes packed.
    Reject possible writes and same-kernel output overlap. Compact
    tensors still bind directly. No dtype or device conversion.

    Insert (torch_cuda_zero, tuple_of_targets) to clear buffers before,
    between or after kernels, or without any kernel. All destinations
    and commands are prepared first. Reservations added during preparation
    or the stream handoff are checked before the first command and before
    activating deferred reads. Accept dense Forge arrays and detached
    Torch CUDA tensors with known storage and non-overlapping layouts.
    Zeroing does not pack or convert. New saves and reservations made
    by earlier operations are checked before subsequent kernels and
    individual clears, including after input packing. A late conflict
    leaves prior work submitted and consumes active deferred reads.
    Catch TorchCudaReservedWriteError for a possible write to a
    reserved range. The exception alone does not imply a safe retry.
    Keep all bindings stable through submission.

    A deferred read can occupy multiple proven read-only slots in one
    batch. Its original bytes remain protected throughout the whole batch.
    Validation failures leave it available. Once submission starts, even
    a partial failure consumes it after ordering the submitted work.

    Pointer writes bypass Torch version counters. Wrap Torch forward in
    torch_cuda_saved_values to guard actual saves, or keep all bytes needed by
    backward read-only through the last use, including through detached
    aliases and inputs without gradients. Use a separate output if unsure.
    """
    return _launch_batch(commands, None, pack_inputs)


def _check_batch_access(prepared, pending, deferred, clears, acquired):
    for native, tensors in clears:
        _check_zero(native, tensors)
    # Later argument registration, compilation or the stream handoff can
    # run Python after earlier kernels were bound. Revisit their original
    # slots only on a new reservation, including newly exported arrays.
    live = _torch_saved._live
    if acquired == live.acquisitions or not live:
        return
    prog = impl.get_runtime().prog
    for command, (compiled, _, _) in zip(prepared, pending):
        if compiled is not torch_cuda_zero:
            _check_kernel_access(command, compiled, deferred, prog)


def _check_kernel_access(command, compiled, deferred, prog):
    function, args = command
    for index, slot, _ in function._primal._torch_batch_layout.arrays:
        value = args[index]
        if isinstance(value, _DENSE_ARRAYS):
            _torch_saved.check_array(value, compiled, slot)
        else:
            if isinstance(value, _DeferredRead):
                value = deferred[value]
            _torch_saved.check(_torch_saved.span(value), prog, compiled, slot)


def _launch_batch(commands, pipeline, pack_inputs):
    import torch

    if type(pack_inputs) is not bool:
        raise TypeError("pack_inputs must be a bool")

    # Materialize lazy producers before taking the input event. Keep every
    # argument alive through submission, even for one-shot iterators.
    prepared = []
    for kernel, args in commands:
        if kernel is torch_cuda_zero and not isinstance(args, (tuple, list)):
            # In particular never iterate an ndarray through host indexing.
            raise TypeError("Pass zero targets as a tuple or list")
        prepared.append((kernel, tuple(args)))
    if not prepared:
        return 0 if pack_inputs else None
    prog, device, caller, default = _streams()
    pending = []
    deferred = {}
    scratch = {} if pack_inputs else None
    ranges = [] if pipeline is not None else None
    registered = set() if len(prepared) > 1 else None
    clears = []
    acquired = _torch_saved._live.acquisitions
    for function, args in prepared:
        if function is torch_cuda_zero:
            targets = _prepare_zero(args, prog, device, default, torch, ranges, registered)
            clears.append(targets)
            pending.append((torch_cuda_zero, targets, ()))
            continue
        if not getattr(function, "_is_wrapped_kernel", False) or function._is_classkernel:
            raise TypeError("Expected a free @ti.kernel function")
        kernel = function._primal
        if kernel.return_type is not None or kernel.autodiff_mode != AutodiffMode.NONE:
            raise TypeError("Torch batches require void primal kernels")
        layout = kernel._torch_batch_layout
        if layout is None:
            layout = kernel._torch_batch_layout = _Layout(kernel)
        pending.append(layout.prepare(kernel, args, device, default, torch, ranges, scratch, deferred, registered))
    if len(pending) != len(clears):
        config, caps = prog.config(), prog.get_device_caps()
    for native, tensors in clears:
        _check_zero(native, tensors)
    order = _handoff(caller, default) if pipeline is None else pipeline._stage(default, ranges)
    packed_bytes = 0
    if deferred:
        # A failed final admission must leave pending reads available.
        check = partial(_check_batch_access, prepared, pending, deferred, clears, acquired)
        order = _consume_deferred(order, deferred, preflight=check)
    with order:
        if not deferred:
            _check_batch_access(prepared, pending, deferred, clears, acquired)
        # Torch dispatch hooks can save values between commands, even
        # between two clears. After a new reservation check only the
        # operation about to run. A completed output can now be a reader.
        live = _torch_saved._live
        for command, (compiled, context, copies) in zip(prepared, pending):
            if compiled is torch_cuda_zero:
                native, tensors = context
                for array in native:
                    # A new export needs a versioned clear even when
                    # there has been no new reservation.
                    _check_native_zero(array)
                    prog.fill_uint(array.arr, 0)
                if tensors:
                    with torch.cuda.stream(default) if caller != default else nullcontext():
                        for tensor in tensors:
                            if live.acquisitions != acquired and live:
                                _torch_saved.check(_torch_saved.span(tensor))
                            tensor.zero_()
                continue
            if copies:
                # Avoid staging for an already blocked command. The
                # copies themselves can install more guards.
                if live.acquisitions != acquired and live:
                    _check_kernel_access(command, compiled, deferred, prog)
                with torch.cuda.stream(default):
                    for source, destination in copies:
                        if _torch_saved._external_writes:
                            _torch_saved.check(_torch_saved.span(source), reader=True)
                        destination.copy_(source)
                        packed_bytes += destination.nbytes
            if live.acquisitions != acquired and live:
                _check_kernel_access(command, compiled, deferred, prog)
            prog.compile_and_launch_kernel(config, caps, compiled, context)
    return packed_bytes if pack_inputs else None


def _check_strided_write(tensor):
    # Each successive axis must place its next slice beyond the full span
    # already occupied by faster axes. Reject ambiguous layouts as well as
    # obvious overlap such as a broadcast destination.
    extent = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride < extent:
                raise BufferError("Torch CUDA pipeline requires non-overlapping writes")
            extent += (size - 1) * stride


def _storage_bounds(tensor):
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


def _covers_result(source, result):
    # A pointer match cannot establish ownership, especially after a DLPack
    # round trip. Require an actual view of the same typed Torch storage.
    if source.dtype != result.dtype or source.untyped_storage() is not result.untyped_storage():
        return False
    if not result.numel():
        return True
    if source.is_contiguous():
        begin, end = _torch_saved.span(source)
        lo, hi = _torch_saved.span(result)
        return begin <= lo and hi <= end

    # Byte spans alone include holes. Prove each result index maps to an
    # in-bounds source index, using element offsets in their common storage.
    def axes(tensor):
        return sorted(((s, n) for n, s in zip(tensor.shape, tensor.stride()) if n > 1 and s), reverse=True)

    offset = result.storage_offset() - source.storage_offset()
    if offset < 0:
        return False
    source_axes, result_axes = axes(source), axes(result)
    if not offset and source_axes == result_axes:
        return True

    # Represent the origin and each result step as nonnegative advances
    # along source axes. All coordinates are maximal at the far corner.
    # A greedy decomposition may fail for exotic layouts. Never guess.
    remaining = [size - 1 for _, size in source_axes]
    advances = [(offset, 1)] + [(stride, size - 1) for stride, size in result_axes]
    for step, repeats in advances:
        for i, (stride, _) in enumerate(source_axes):
            advance, step = divmod(step, stride)
            remaining[i] -= advance * repeats
            if remaining[i] < 0:
                return False
            if not step:
                break
        if step:
            return False
    return True


def _rebind_result(reads, origins, result):
    """Use a foreign view only as geometry on a declared read.

    Independent DLPack storage has its own lifetime and version counter.
    Never keep it in the read ticket or infer a new owner from its address.
    """
    if not result.numel() or result.untyped_storage().resizable():
        raise ValueError("Expected a nonempty fixed-storage alias covered by a declared read")
    start, end = _torch_saved.span(result)
    match = None
    managed = False
    for source, origin in zip(reads, origins):
        if source.dtype != result.dtype or source.is_conj() or source.is_neg() or source.is_inference():
            continue
        lo, hi = _torch_saved.span(source)
        if start < lo or end > hi:
            continue
        offset, remainder = divmod(start - lo, source.element_size())
        if remainder:
            continue
        view = source.detach().as_strided(result.shape, result.stride(), source.storage_offset() + offset)
        # Bounding bytes can include gaps. Prove element coverage using
        # the existing strided subview rules on the canonical allocation.
        if not _covers_result(source, view):
            continue
        if match is not None and match.untyped_storage() is not view.untyped_storage():
            raise ValueError("Ambiguous storage for a returned alias")
        match = view
        # Another DLPack wrapper could itself have lost the allocation's
        # version counter. A direct Forge array supplies a pinned export.
        managed |= _native_source(origin) or source.untyped_storage().resizable()
    if match is None:
        raise ValueError("Deferred alias must be covered by a declared read")
    if not managed:
        raise ValueError("Rebind aliases from Torch-owned storage or declare the Forge array directly")
    return match


class _PipelineOrder:
    """Ordering shared only by explicitly cooperating pipeline scopes."""

    def __init__(self):
        self.users = 0
        self.busy = False
        self.sequence = -1
        self.next_sweep = 32
        self.seen = {}
        self.history = {}
        self.loans = {}
        self.tails = {}

    def release_through(self, seen):
        # A later use of the same span supersedes the old stamp. Retain
        # every other stream's loan, even when the storage is identical.
        for key in tuple(self.loans):
            if self.history[key][0] <= seen.get(key[0], -1):
                del self.loans[key]

    def stamp(self, stream, event):
        # Freeze the dependencies at record time. Waiting for this event
        # cannot prove anything about later waits on the producer stream.
        # Keep sequence numbers only, never a chain of earlier events.
        seen = self.seen.get(stream)
        return self.sequence, event, seen.copy() if seen else None

    def enter(self, default):
        # The new owner's preceding work joins the default stream before
        # this call. Even a worker used by an older scope needs this fence.
        event = default.record_event()
        self.sequence += 1
        self.start = self.stamp(default.cuda_stream, event)
        self.users += 1


class _TorchCudaPipeline:
    """Track stage events, byte ranges and outstanding foreign storage loans."""

    def __init__(self, owner, default, allow_strided, share=None):
        self._allow_strided = allow_strided
        self._owner = owner
        self._thread = get_ident()
        self._generation = impl.runtime_generation()
        self._default = default
        self._order = order = _PipelineOrder() if share is None else share._order
        order.enter(default)
        self._seen = order.seen
        self._history = order.history
        self._loans = order.loans
        self._tails = order.tails
        self._active_access = None
        self._return_ranges = None

    def _check_submission(self):
        if self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("Torch CUDA pipeline is closed, on another thread or from a previous runtime")
        if self._order.busy:
            raise RuntimeError("Cannot submit nested stages to a Torch CUDA pipeline")

    @contextmanager
    def _submission(self):
        self._check_submission()
        self._order.busy = True
        try:
            yield
        finally:
            self._order.busy = False

    def _wait(self, stream, dependencies):
        key = stream.cuda_stream
        seen = self._seen.setdefault(key, {})
        for src, (seq, event, prior) in dependencies.items():
            if seq > seen.get(src, -1):
                stream.wait_event(event)
                seen[src] = seq
                # Copies and later conflicting uses can be separated by
                # several workers. Only inherit a successfully waited prefix.
                if prior:
                    for other, through in prior.items():
                        if other != key and through > seen.get(other, -1):
                            seen[other] = through

    def retire_completed(self):
        """Poll recorded stages between submissions in a long-lived group.

        Drop completed range records and their storage loans, including
        those of linked peers. Return the number of loans dropped, not
        distinct allocations or completed frees. Other owners, saved
        tensors and pending reads keep their own references. No host
        wait or new stream dependency is requested.
        """
        with self._submission():
            _streams()
            before = len(self._loans)
            self._retire_completed()
            return before - len(self._loans)

    def _retire_completed(self):
        # A long pipeline can visit a different slice every frame. Query
        # each distinct event once per sweep, never wait for a slow reader.
        events = {seq: event for seq, event, _ in self._history.values()}
        done = {seq for seq, event in events.items() if event.query()}
        if done:
            # Sibling scopes keep references to both dictionaries.
            for span in [key for key, stamp in self._history.items() if stamp[0] in done]:
                del self._history[span]
                self._loans.pop(span, None)

    def _wait_for_ranges(self, stream, ranges):
        order = self._order
        key = stream.cuda_stream
        default = self._default.cuda_stream
        # A later conflict on a source stream covers earlier ones and the
        # entry fence. Never sample the live stream tail at consumption time.
        waits = {} if key == default else {default: order.start}
        for (src, start, end, written), stamp in self._history.items():
            if src == key or (src in waits and waits[src][0] >= stamp[0]):
                continue
            for lo, hi, write in ranges:
                if (written or write) and lo < end and start < hi:
                    waits[src] = stamp
                    break
        self._wait(stream, waits)

    @contextmanager
    def _stage(self, stream, ranges, *, completion=None):
        order = self._order
        if order.sequence >= order.next_sweep:
            order.next_sweep = order.sequence + 32
            if len(self._history) >= 64:
                self._retire_completed()
        self._wait_for_ranges(stream, ranges)
        try:
            yield
        finally:
            # A failed submission can have written part of its output.
            order.sequence += 1
            key = stream.cuda_stream
            try:
                if completion is None:
                    completion = stream.record_event()
                else:
                    stream.record_event(completion)
                stamp = order.stamp(key, completion)
            except BaseException:
                # There is no event for peers or a later retry to wait on.
                # Complete this stream before dropping any native pins,
                # including those not yet represented in the history.
                stream.synchronize()
                for loan in tuple(self._loans):
                    if loan[0] == key:
                        del self._loans[loan]
                raise
            if key != self._default.cuda_stream:
                self._tails[key] = stamp
            for lo, hi, write in ranges:
                # Keep reads and writes distinct: a subsequent read cannot
                # replace a writer that other readers still need to await.
                self._history[key, lo, hi, write] = stamp

    def write_status(self, buffer):
        """Inspect a potential write on the current Torch stream without waiting.

        'protected' requires releasing a live reservation first. 'pending'
        indicates a conflicting event on another stream that this stream has
        not waited for yet. 'ordered' means no such incomplete event was
        found. Query on the default stream for a Forge batch.

        This is a scheduling hint for declared ranges in this pipeline, not
        a reservation, layout check or host completion test. The pipeline
        still performs its normal entry fence, checks and ordering at use.
        """
        import torch

        self._check_submission()
        prog, device, stream, _ = _streams()
        lo, hi = _buffer_span(buffer, prog, device, torch)
        if _torch_saved._live.overlaps(lo, hi):
            return "protected"

        # Use the recorded access, never the live tail of a worker. A write
        # conflicts with both readers and writers. Do not consume the event
        # or change _seen: the caller may pick another slot.
        key = stream.cuda_stream
        seen = self._seen.get(key, {})
        for (src, start, end, _), (seq, event, _) in self._history.items():
            if src != key and lo < end and start < hi and seq > seen.get(src, -1) and not event.query():
                return "pending"
        return "ordered"

    def readback(self, sources, *, pack=True, as_values=False):
        """Snapshot a read stage on the current stream, including peer writes.

        Accept the same compact sources and return the same host ticket as
        torch_cuda_readback. Subsequent pipeline writes wait for the source
        read, not for later host consumption. For a packed batch only the
        packing step uses the original sources. With pack=False writes
        wait through the final direct copy. Wait for the ticket even if
        the pipeline has already returned. Set as_values=True for a flat
        tuple of Python numbers instead of shaped host tensors.
        Between stages on the submitting thread, wait() also drops storage
        loans covered by the completed copy and its recorded dependencies.
        """
        with self._submission():
            return _readback(sources, self, pack, as_values)

    def launch_batch(self, commands, *, pack_inputs=False):
        """Order a batch by its original ranges, with no immediate return edge.

        As in launch_torch_batch, explicit input packing returns bytes copied.
        torch_cuda_zero commands are writes in this stage, in batch order.
        """
        with self._submission():
            return _launch_batch(commands, self, pack_inputs)

    @contextmanager
    def access(self, *, reads=(), writes=()):
        """Declare in-place uses as writes. Reads remain protected through
        the stage event. Writes exclude reentry during registration and
        admission, then the body owns them and may dispatch a checked Graph.
        With a Forge ndarray, Torch import or deferred read, yield
        resolved tensors in reads-then-writes order.
        """
        with self._access(reads, writes) as (_, _, resolved):
            yield resolved

    def apply(self, operation, *inputs, out=None, allow_tuple=False):
        """Call a Torch operation on read-only inputs on the current stream.

        By default return one fresh Torch tensor. With allow_tuple=True,
        the operation may also return a flat tuple of fresh tensors with
        optional None entries. Preserve at least one tensor. The entire
        result shares one producer event. Use a checked stage for each
        later consumer, including consumers of sibling views.

        To write existing Forge arrays, pass out=array or a nonempty
        tuple of disjoint arrays. Write and return the supplied views
        in order without rebinding or resizing.
        A failed call can leave partial writes. Use checked stages for
        subsequent accesses, including through the returned views.

        Pass all shared inputs explicitly. Use access(writes=...) for
        in-place operations or other output layouts.
        """
        import torch

        if type(allow_tuple) is not bool:
            raise TypeError("allow_tuple must be a bool")
        if out is not None:
            if allow_tuple:
                raise ValueError("allow_tuple is for fresh results only. Pass a tuple of destinations to out")
            multiple, destinations = _forge_destinations(out, "Pipeline")
            with self._access(inputs, destinations, disjoint="Pipeline out") as (_, _, resolved):
                # Native targets always resolve to detached views. Check the
                # result inside the stage so failures still publish the last
                # use of every input and destination to linked pipelines.
                sources, targets = resolved[: len(inputs)], resolved[len(inputs) :]
                result = operation(*sources, out=targets if multiple else targets[0])
                _check_forge_result(result, multiple, targets, destinations, "pipeline")
                return result

        with self._access(inputs, (), disjoint="Pipeline apply") as (device, ranges, resolved):
            if resolved is not None:
                inputs = resolved
            sources = tuple(_storage_bounds(t) for t in inputs)
            result = operation(*inputs)
            produced = []
            if allow_tuple and isinstance(result, tuple):
                values = tuple(value for value in result if value is not None)
                if not values:
                    raise ValueError("Return at least one fresh Torch tensor")
            else:
                values = (result,)
            for value in values:
                self._track_fresh(value, device, sources, produced, torch, allow_saved=True)
            ranges.extend(produced)
            return result

    def _track_fresh(self, result, device, sources, produced, torch, *, allow_saved):
        # Track whole allocations in a temporary list. A rejected alias
        # must not turn a read into a writer in the shared history.
        bounds = self._track_range(result, device, True, produced, torch, fresh=True)
        result.record_stream(self._owner)
        if bounds[0] == bounds[1]:
            # Empty allocations can share the null pointer. Reject an
            # actual input alias without rejecting independent empties.
            _, _, reads, writes, _ = self._active_access
            if any(t.untyped_storage() is result.untyped_storage() for t in reads + writes):
                raise ValueError("Expected fresh storage for empty results")
        elif _torch_saved._overlaps(bounds, sources):
            raise ValueError("Expected fresh storage disjoint from the stage arguments")
        # A DLPack wrapper can have a different storage base and its own
        # deleter. record_stream cannot protect that allocation on return.
        if not result.untyped_storage().resizable():
            raise ValueError("Expected fresh Torch-owned storage")
        if _torch_saved._live:
            # A differentiable operation may save its own fresh output.
            # Returning it does not write it again. Exclude active writers.
            _torch_saved.check(bounds, reader=allow_saved)
        if self._owner.cuda_stream != self._default.cuda_stream:
            result.record_stream(self._default)

    def publish(self, *results):
        """Expose fresh Torch allocations to later stages without closing this pipeline.

        Call inside access or a staged backward on its stream after producing
        the results. All writes must be ordered on that stream before exit.
        Declare existing destinations as writes before entry instead. Skip
        absent gradients and pass only fresh, Torch-owned CUDA tensors.
        """
        self._publish(results, defer=False)

    def defer_call(self, operation, *inputs, rebind_aliases=False):
        """Call a read-only module and return a tuple of future reads.

        The module sees only resolved inputs. Return a tensor or a tuple
        following defer_results, on the current stream. No retained uses,
        input mutations or undeclared storage are permitted.
        """
        if type(rebind_aliases) is not bool:
            raise TypeError("rebind_aliases must be a bool")
        with self.access(reads=inputs) as resolved:
            sources = inputs if resolved is None else resolved
            if any(t.is_inference() for t in sources):
                raise ValueError("Read-only inputs need Torch version counters")
            versions = tuple(t._version for t in sources)
            # Separate metadata from the caller's objects. Preserve grad
            # connectivity for a module that differentiates its inputs.
            args = tuple(t.view_as(t) if t.requires_grad else t.detach() for t in sources)
            result = operation(*args)
            if versions != tuple(t._version for t in sources):
                raise RuntimeError("A read-only operation modified its input")
            results = result if isinstance(result, tuple) else (result,)
            return self.defer_results(*results, rebind_aliases=rebind_aliases)

    def defer_results(self, *results, rebind_aliases=False):
        """Reserve one future read per result and publish only fresh storage.

        Call on the producing stream inside access or a staged backward.
        Each tensor must be fresh or a read-only view covered by a declared
        input. Declare all shared inputs. Existing destinations are excluded.
        Return a tuple of deferred reads in order, preserving None entries.
        No layout conversion or implicit detach of differentiable tensors.
        With rebind_aliases=True a detached foreign view may describe a
        subview of a declared read. Retire the foreign wrapper after return.
        The ticket uses the declared storage and its version counter.
        """
        if type(rebind_aliases) is not bool:
            raise TypeError("rebind_aliases must be a bool")
        return self._publish(results, defer=True, rebind_aliases=rebind_aliases)

    def _publish(self, results, *, defer, rebind_aliases=False):
        import torch

        if self._active_access is None or self._thread != get_ident() or self._generation != impl.runtime_generation():
            raise RuntimeError("Publish inside an active Torch CUDA stage on its submitting thread")
        if not results:
            raise ValueError("Publish at least one fresh Torch tensor")
        _, device, stream, _ = _streams()
        active, ranges, reads, writes, origins = self._active_access
        if stream.cuda_stream != active.cuda_stream:
            raise RuntimeError("Publish on the active Torch CUDA stage stream")
        inputs = tuple(_storage_bounds(t) for t in reads + writes)
        produced = []
        if rebind_aliases:
            results = list(results)
        for index, result in enumerate(results):
            if defer:
                if result is None:
                    continue
                _check_deferred(result, device, torch, self._allow_strided)
                storage = _storage_bounds(result)
                if _torch_saved._overlaps(storage, inputs):
                    if writes and _torch_saved._overlaps(storage, inputs[len(reads) :]):
                        raise ValueError("Deferred results cannot borrow a stage destination")
                    if not any(_covers_result(t, result) for t in reads):
                        if not rebind_aliases:
                            raise ValueError("Deferred alias must be covered by a declared read")
                        results[index] = _rebind_result(reads, origins, result)
                    # A borrowed view has no new producer. Preserve its
                    # original writer and this stage's independent read.
                    continue
            self._track_fresh(result, device, inputs, produced, torch, allow_saved=False)
        # All results share the existing stage event, also on body failure.
        # An invalid output leaves the entire publication unregistered.
        if not defer:
            ranges.extend(produced)
            return None

        # Reserve only after checking the entire tuple. Repeated outputs
        # and aliases can have independent last readers.
        pending = []
        try:
            for result in results:
                if result is None:
                    pending.append(None)
                    continue
                # Only propagate native ordering through the canonical
                # storage, including a checked rebind. Never match pointers.
                storage = result.untyped_storage()
                native = not storage.resizable() and any(
                    _native_source(origin) and source.untyped_storage() is storage
                    for origin, source in zip(origins, reads)
                )
                pending.append(_DeferredRead(result.detach(), native=native))
            ranges.extend(produced)
            return tuple(pending)
        except BaseException:
            for item in pending:
                if item is not None:
                    item.close()
            raise

    def _track_range(self, tensor, device, write, ranges, torch, *, fresh=False):
        if not isinstance(tensor, torch.Tensor) or tensor.device != device:
            raise TypeError(f"Expected Torch tensors on {device}")
        if tensor.layout != torch.strided or tensor.is_nested:
            raise BufferError("Torch CUDA pipeline requires dense strided tensors")
        if not tensor.is_contiguous():
            if not self._allow_strided:
                raise BufferError("Torch CUDA pipeline requires compact tensors")
            if write and tensor.numel():
                _check_strided_write(tensor)
        # A fresh producer can initialize the whole allocation and return
        # just a slice. Order future consumers of any sibling view too.
        bounds = _storage_bounds(tensor) if fresh else _torch_saved.span(tensor)
        if bounds[0] < bounds[1]:
            ranges.append((*bounds, write))
        return bounds

    def _pin_foreign(self, stream, reads, writes):
        if stream.cuda_stream != self._default.cuda_stream:
            # record_stream protects Torch allocator blocks only. A
            # DLPack storage owns the independent CUDA lease instead.
            # Keep the storage, not its mutable Tensor wrapper, until
            # completion or a return edge to the deallocation stream.
            for tensors, write in ((reads, False), (writes, True)):
                for tensor in tensors:
                    storage = tensor.untyped_storage()
                    if not storage.resizable() and tensor.nbytes:
                        lo, hi = _torch_saved.span(tensor)
                        self._loans[stream.cuda_stream, lo, hi, write] = storage

    @contextmanager
    def _access(self, reads, writes, *, disjoint=None, saved_inputs=0):
        import torch

        with self._submission():
            # tuple(ndarray) would fall back to host-side indexed reads.
            single = (torch.Tensor, Ndarray, ExternalDenseView)
            if isinstance(reads, single) or isinstance(writes, single):
                raise TypeError("Pass a sequence of tensors, even for one tensor")
            reads, writes = tuple(reads), tuple(writes)
            if not reads and not writes:
                raise ValueError("Declare the tensors read or written by this stage")
            prog, device, stream, _ = _streams()
            deferred = {}
            sources = _resolve_arrays(reads, prog, device, torch, deferred)
            targets = _resolve_arrays(writes, prog, device, torch)
            converted = sources is not reads or targets is not writes
            origins = reads
            reads, writes = sources, targets
            ranges = []
            # Compute each span once for ordering and reservation. A
            # deferred result can take over a read during this stage.
            sources = tuple(self._track_range(t, device, False, ranges, torch) for t in reads)
            targets = tuple(self._track_range(t, device, True, ranges, torch) for t in writes)
            if disjoint and targets and _torch_saved._live:
                # Preserve reservation errors before the alias check.
                for bounds in targets:
                    _torch_saved.check(bounds)
            if saved_inputs and not targets and not _torch_saved._external_writes:
                sources = sources[saved_inputs:]
            delegate = writes and not disjoint
            with _stage_guard(sources, () if delegate else targets, writes, disjoint):
                order = self._stage(stream, ranges)
                if deferred:
                    order = _consume_deferred(order, deferred)
                if delegate:
                    order = _enter_writing_stage(order, reads + writes, stream, targets)
                else:
                    for tensor in reads + writes:
                        tensor.record_stream(stream)
                with order:
                    self._pin_foreign(stream, reads, writes)
                    self._active_access = stream, ranges, reads, writes, origins
                    try:
                        with _torch_saved._ReadStage(reads):
                            yield device, ranges, reads + writes if converted else None
                    finally:
                        self._active_access = None

    def snapshot_saved(self, groups, *, before_writing):
        """Copy overlapping CUDA saves after forward, before their first unpack.

        Call between stages on the groups' collecting thread and stream.
        Pass groups whose backward uses only the saved tensors for these
        bytes and accepts a clone. Workspace references cannot be redirected.
        Return bytes copied, once per actual save even across nested groups.
        Other readers can still prevent reuse. Use a checked write afterwards.
        """
        import torch

        self._check_submission()
        prog, device, _, _ = _streams()
        buffers = _snapshot_buffers(before_writing, prog, device, torch, allow_views=True)
        selected = _torch_saved._select_saves(groups, tuple(map(_torch_saved.span, buffers)), device)
        if not selected:
            return 0
        try:
            sources = tuple(selected.values())
            with torch.inference_mode(False), self.access(reads=sources):
                copies = tuple(t.clone() for t in sources)
                self.publish(*copies)
            self._check_submission()
            total = sum(t.nbytes for t in copies)
            _torch_saved._replace_saves(selected, copies)
            return total
        finally:
            selected.clear()

    def snapshot_reads(self, readers, *, before_writing):
        """Copy selected pending reads off storage needed for reuse.

        Between stages, pass the outstanding handles and the buffers about
        to be overwritten. Keep the handles in their queues. Only overlapping
        values move. Identical views share a copy. Return logical bytes
        copied once per distinct view. Unlisted readers and saves still
        protect their storage. Use a checked write after this operation.
        """
        import torch

        self._check_submission()
        if not isinstance(readers, (tuple, list)):
            raise TypeError("Pass pending readers as a tuple or list")
        prog, device, _, _ = _streams()
        targets = _snapshot_buffers(before_writing, prog, device, torch, allow_views=True)
        spans = tuple(map(_torch_saved.span, targets))
        selected = {}
        sources = {}
        for reader in readers:
            if not isinstance(reader, _DeferredRead):
                raise TypeError("Expected a pending CUDA read")
            tensor = reader._resolve()
            if tensor.device != device:
                raise ValueError("Expected pending reads on the pipeline device")
            if not _torch_saved._overlaps(_torch_saved.span(tensor), spans):
                continue
            # Identical bytes alone do not establish the same logical view.
            key = (tensor.untyped_storage(), tensor.dtype, tensor.storage_offset(), tensor.shape, tensor.stride())
            sources.setdefault(key, tensor)
            selected[reader] = (tensor, key)
        if not selected:
            return 0

        # Read the tensors, not their one-shot reservations. A failed copy
        # still records the stage but must not consume or redirect any reader.
        with torch.inference_mode(False), self.access(reads=tuple(sources.values())):
            copies = {key: value.clone() for key, value in sources.items()}
            self.publish(*copies.values())

        # Pin every replacement before releasing any original. Recheck
        # versions after submission, which may have called back into Python.
        prepared = []
        try:
            for reader, (original, key) in selected.items():
                if reader._resolve() is not original:
                    raise RuntimeError("Deferred read changed during snapshot")
                tensor = copies[key].detach()
                total = reader.snapshot_bytes + tensor.nbytes
                prepared.append((reader, tensor, tensor._version, total, reader._pin(tensor)))
        except BaseException:
            for *_, release in prepared:
                release()
            raise
        for reader, tensor, version, total, release in prepared:
            old = reader._release
            reader._tensor, reader._version = tensor, version
            reader._native = False
            reader._snapshot_bytes, reader._release = total, release
            old()
        return sum(tensor.nbytes for tensor in copies.values())

    def return_only(self, *buffers):
        """Limit this scope's normal return to prior uses of these ranges.

        Call once between stages while another linked scope remains open.
        Include any buffers needed outside the group on the default or
        entering stream. Pass no buffers to leave all work with the group.
        Selection covers declared reads and writes up to exit, including
        peer accesses. It does not cancel pending reads or saved values.
        Exceptions and the last exit still join all submitted stages.
        """
        import torch

        self._check_submission()
        if self._order.users < 2:
            raise RuntimeError("Selective return requires another linked pipeline")
        if self._return_ranges is not None:
            raise RuntimeError("Return ranges already selected")
        prog, device, _, _ = _streams()
        ranges = []
        for value in buffers:
            if isinstance(value, _DeferredRead):
                value = value._resolve()
            lo, hi = _buffer_span(value, prog, device, torch)
            if lo < hi:
                # Returning a range for potential reuse needs both its
                # writers and its readers, just like the next checked write.
                ranges.append((lo, hi, True))
        self._return_ranges = ranges

    def _close(self, *, normal=False):
        self._thread = None
        self._order.users -= 1
        try:
            self._return_work(normal)
        except BaseException:
            # A failed return must not make outstanding writes visible
            # early. Only drain recorded prefixes, not live worker tails.
            for _, event, _ in self._tails.values():
                event.synchronize()
            self._loans.clear()
            self._tails.clear()
            raise

    def _return_work(self, normal):
        if normal and self._return_ranges is not None and self._order.users:
            if self._return_ranges:
                self._wait_for_ranges(self._default, self._return_ranges)
            # Even an empty return can retire earlier loans. A checked
            # default-stream consumer may already have returned their
            # dependency. Keep later or unordered storage with the group.
            if self._loans:
                seen = self._seen.get(self._default.cuda_stream, {})
                self._order.release_through(seen)
            return
        self._wait(self._default, self._tails)
        # This exit returns all work so far, including work from peers.
        # Other workers still need the history when the next stage enters.
        self._loans.clear()
        self._tails.clear()
        if not self._order.users:
            self._history.clear()
            self._seen.clear()


@contextmanager
def torch_cuda_pipeline(*, allow_strided=False, share=None):
    """Order a step of strict Forge batches and declared Torch operations.

    Bring storage ready on the entering stream. Within the scope use only
    launch_batch, apply, readback and access stages for shared data. Publish fresh
    outputs inside their producing stage for use by later stages. On exit
    both Forge and the entering stream receive the return dependency
    without a host wait.

    Pass share=another_open_pipeline on this thread before exchanging data
    with it. Both scopes order their declared accesses together. Each entry
    imports its caller's ready work. By default each exit joins all stages
    so far. Use return_only to narrow a linked scope's normal return.
    Keep using checked stages while sharing. Stages cannot nest across these
    scopes. Use a single pipeline when independent scopes are unnecessary.

    Set allow_strided=True for Torch stages that support strided views.
    Track enclosing byte ranges, including gaps. Writes must be provably
    non-overlapping. This never packs tensors or changes Forge kernel binding.
    """
    if type(allow_strided) is not bool:
        raise TypeError("allow_strided must be a bool")
    _, _, owner, default = _streams()
    if share is not None:
        if not isinstance(share, _TorchCudaPipeline):
            raise TypeError("Expected an open Torch CUDA pipeline to share ordering")
        share._check_submission()
    with _handoff(owner, default):
        pipeline = _TorchCudaPipeline(owner, default, allow_strided, share)
        try:
            yield pipeline
        except BaseException:
            pipeline._close()
            raise
        else:
            pipeline._close(normal=True)
