import sys

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._storage_view import (
    DenseNdarrayView,
    StorageDescription,
)


_DLCPU = 1
_DLCUDA = 2
_DLCUDA_HOST = 3
_DLCUDA_MANAGED = 13


class _DLPackStreamError(BufferError):
    """The producer could not hand its CUDA storage to the consumer stream."""


class ExternalDenseView(DenseNdarrayView):
    """Managed zero-copy dense storage imported from an external provider."""

    __slots__ = ("_cuda_dlpack", "_torch_import")

    def __init__(self, source, description):
        super().__init__(source, description)
        self._cuda_dlpack = False
        self._torch_import = None

    @property
    def provider(self):
        return self._source.provider

    @property
    def device(self):
        return self._source.device_type, self._source.device_id

    @property
    def allocation_bytes(self):
        return self._source.allocation_bytes

    @property
    def closed(self):
        return self._source.closed

    @property
    def _graph_submission_guard(self):
        # A raw invocation borrows the wrapper only for this call. A binding
        # pins the wrapper but cannot extend an explicitly closed import.
        if self._cuda_dlpack:
            return self._check_graph_live
        return None

    def _check_graph_live(self):
        if self._source.closed:
            raise RuntimeError("External dense storage is stale or retired")

        if self._torch_import is not None:
            _, storage, address, size = self._torch_import
            if storage.data_ptr() != address or storage.nbytes() != size:
                # set_ on the producer wrapper is fine. Resizing its storage
                # can invalidate the address already published to the runtime.
                self.close()
                raise RuntimeError("Torch CUDA storage changed after DLPack import")

    @property
    def runtime_argument(self):
        if self._torch_import is not None:
            self._check_graph_live()
        return super().runtime_argument

    def _invalidate_runtime(self):
        self._torch_import = None

    def close(self):
        self._source.close()
        self._torch_import = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError("external dense view is already closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def _current_program():
    program = impl.get_runtime().prog
    if program is None:
        raise RuntimeError("external storage import requires ti.init()")
    return program


def _normalize_dlpack_device(source):
    device_query = getattr(source, "__dlpack_device__", None)
    if device_query is None:
        raise TypeError("source does not implement __dlpack_device__")
    device = tuple(device_query())
    if len(device) != 2:
        raise BufferError("__dlpack_device__() must return (device_type, device_id)")
    try:
        return int(device[0]), int(device[1])
    except (TypeError, ValueError) as exc:
        raise BufferError("DLPack device values must be integers") from exc


def _validate_device_for_program(device_type):
    arch = impl.current_cfg().arch
    if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        if device_type not in (_DLCPU, _DLCUDA_HOST):
            raise BufferError("DLPack device is incompatible with the CPU backend")
        return
    if arch == _ti_core.Arch.cuda:
        if device_type not in (_DLCUDA, _DLCUDA_MANAGED):
            raise BufferError("DLPack device is incompatible with the CUDA backend")
        return
    raise BufferError(
        "the current backend cannot import DLPack storage without copying"
    )


def _request_capsule(source, device_type):
    exporter = getattr(source, "__dlpack__", None)
    if exporter is None:
        raise TypeError("source does not implement __dlpack__")

    stream = 1 if device_type in (_DLCUDA, _DLCUDA_MANAGED) else None
    modern_kwargs = {
        "max_version": (1, 0),
        "copy": False,
    }
    if stream is not None:
        modern_kwargs["stream"] = stream
    try:
        return exporter(**modern_kwargs)
    except TypeError:
        pass

    if stream is not None:
        try:
            return exporter(stream=stream)
        except TypeError as exc:
            raise _DLPackStreamError(
                "CUDA DLPack export failed with the Forge consumer stream"
            ) from exc
    return exporter()


def _from_dlpack(source, *, element_shape=(), layout="aos", access="readwrite"):
    device_type, _ = _normalize_dlpack_device(source)
    _validate_device_for_program(device_type)
    capsule = _request_capsule(source, device_type)
    native = _ti_core._import_dlpack_capsule(
        _current_program(),
        capsule,
        tuple(int(extent) for extent in element_shape),
        layout,
        access,
    )
    description = StorageDescription(native.description)
    if not description.supported:
        native.close()
        raise BufferError(
            "DLPack storage cannot form an executable dense view: "
            f"{description.failure_reason}"
        )
    if not description.properties["ndarray_abi_compatible"]:
        native.close()
        raise BufferError(
            "DLPack kernel bindings currently require compact AOS storage"
        )
    view = ExternalDenseView(native, description)
    # Only this factory pairs the imported handle with its own descriptor.
    view._cuda_dlpack = native.device_type in (_DLCUDA, _DLCUDA_MANAGED)
    return view


def from_dlpack(
    source,
    *,
    element_shape=(),
    access="readwrite",
    copy=False,
):
    """Import a DLPack producer as a strict zero-copy dense storage view.

    The current executable contract accepts CPU storage on CPU and CUDA storage
    on CUDA. Cross-device imports and materialization are intentionally
    rejected. The returned view keeps the producer allocation alive until
    ``close()`` or runtime finalization.
    """

    if copy is not False:
        raise ValueError("Forge from_dlpack() currently requires copy=False")
    # Export independent metadata so a later set_ on the caller's wrapper
    # cannot redirect the producer retained by an in-flight native lease.
    # Leave Torch's own autograd export restrictions in force.
    base = None
    if (
        type(source) is getattr(sys.modules.get("torch"), "Tensor", None)
        and source.is_cuda
        and "__dlpack__" not in vars(source)
        and "__dlpack_device__" not in vars(source)
    ):
        if source.is_neg() or source.is_conj():
            raise BufferError("DLPack import requires an untransformed Torch CUDA tensor")
        if not source.requires_grad:
            base = source.detach()
    view = _from_dlpack(
        source if base is None else base,
        element_shape=tuple(int(extent) for extent in element_shape),
        access=access,
    )
    # Explicit Torch imports can travel back to the producer without a
    # parallel table of mutable Tensor wrappers. Keep the original version
    # counter and independent metadata. Never infer a producer from a pointer.
    if view._cuda_dlpack and base is not None:
        address = getattr(view._source, "_cuda_dlpack_base", None)
        if address is None:
            return view
        props = view.descriptor.properties
        if (
            base.data_ptr() != address() + props["reachable_begin"]
            or base.nbytes != props["reachable_end"] - props["reachable_begin"]
        ):
            view.close()
            raise BufferError("Torch CUDA storage does not match its DLPack span")
        storage = base.untyped_storage()
        view._torch_import = (base, storage, storage.data_ptr(), storage.nbytes())
        impl.get_runtime().register_runtime_object(view)
    return view


def from_external(
    source,
    *,
    provider=None,
    element_shape=(),
    access="readwrite",
    copy=False,
):
    """Adapt a qualified external tensor through the unified storage protocol.

    Vulkan accepts Torch aliases of open ``torch_access_session`` allocations.
    Preparing a view does not transfer ownership: consume it inside
    ``vulkan_access(views)``. Ordinary CUDA allocations are rejected on Vulkan.
    """

    if provider == "torch_vulkan" or (provider is None and impl.current_cfg().arch == _ti_core.Arch.vulkan):
        from ._torch_vulkan import TorchVulkanView, _from_torch_vulkan

        if copy is not False or access != "readwrite":
            raise ValueError("Torch Vulkan views require copy=False and access='readwrite'")
        if isinstance(source, TorchVulkanView):
            source._session._check_open()
            if element_shape:
                raise ValueError("An existing TorchVulkanView cannot be reinterpreted")
            return source
        return _from_torch_vulkan(source, element_shape=element_shape)
    if provider not in (None, "dlpack"):
        raise ValueError(
            "from_external() supports providers 'dlpack' and 'torch_vulkan'; "
            "use import_external_allocation() for raw external allocations"
        )
    if isinstance(source, ExternalDenseView):
        if source.closed:
            raise RuntimeError("external dense view is already closed")
        if element_shape or access != "readwrite" or copy is not False:
            raise ValueError(
                "an existing ExternalDenseView cannot be reinterpreted"
            )
        return source
    return from_dlpack(
        source,
        element_shape=element_shape,
        access=access,
        copy=copy,
    )


def _adapt_external_array(source, *, element_shape=(), layout="aos"):
    """Best-effort adapter behind historical NumPy/Torch/Paddle signatures."""

    if layout != "aos":
        return None
    if impl.current_cfg().arch == _ti_core.Arch.vulkan:
        from ._torch_vulkan import _from_torch_vulkan

        # Known shared storage must never silently enter the historical CPU
        # staging path when its view or ownership contract is invalid.
        return _from_torch_vulkan(source, element_shape=element_shape, required=False)
    if not hasattr(source, "__dlpack__") or not hasattr(
        source, "__dlpack_device__"
    ):
        return None
    # Historical CPU external arrays are consumed synchronously. Their direct
    # ABI path is already zero-copy and avoids per-call owner registration;
    # explicit from_dlpack() remains available when managed reuse is desired.
    try:
        device_type, _ = _normalize_dlpack_device(source)
    except (BufferError, TypeError, ValueError, RuntimeError):
        return None
    if impl.current_cfg().arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        if device_type in (_DLCPU, _DLCUDA_HOST):
            return None
    try:
        return _from_dlpack(
            source,
            element_shape=element_shape,
            layout=layout,
            access="readwrite",
        )
    except _DLPackStreamError:
        raise
    except (BufferError, TypeError, ValueError, RuntimeError):
        return None


# Internal compatibility alias for extensions that imported the old helper.
_legacy_external_view = _adapt_external_array


def capabilities():
    """Return the strict provider capabilities for the active runtime."""

    arch = impl.current_cfg().arch
    if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        devices = ("cpu", "cuda_host")
    elif arch == _ti_core.Arch.cuda:
        devices = ("cuda", "cuda_managed")
    else:
        devices = ()
    return {
        "schema_version": 1,
        "provider": "dlpack",
        "backend": _ti_core.arch_name(arch),
        "zero_copy": bool(devices),
        "devices": devices,
        "copy_fallback": False,
        "layouts": ("compact", "aos"),
        "access": ("readwrite",),
    }
