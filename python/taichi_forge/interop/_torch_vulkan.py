"""A Vulkan-owned compact ndarray with a stream-ordered PyTorch CUDA alias."""

from contextlib import ExitStack, contextmanager
import math
import threading

from taichi_forge._lib import core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.matrix import MatrixNdarray, MatrixType, VectorNdarray
from taichi_forge.lang.util import cook_dtype, to_numpy_type
from ._vulkan_cuda import _normalize_shape


def capabilities():
    facts = {}
    if impl.current_cfg().arch == core.Arch.vulkan and hasattr(core, "_torch_vulkan_device_caps"):
        facts = core._torch_vulkan_device_caps(impl.get_runtime().prog)
    return {
        "hardware": facts,
        "candidate": bool(facts and facts["vendor_id"] == 0x10DE
                          and facts["external_memory"] and facts["external_semaphore"]),
        "requires_at_open": ("exportable_handle_types", "matching_device_uuid", "same_cuda_context"),
        "grouped_access": hasattr(getattr(core, "_TorchVulkanBuffer", None), "begin_group"),
        "graphics_buffers": bool(facts.get("graphics_buffers", False)),
        "copy_fallback": False,
    }


class TorchVulkanBuffer:
    """Allocate once, then alternate ordinary Vulkan launches and Torch access scopes."""

    def __init__(self, dtype, shape, *, device=None, graphics=False):
        """Set graphics=True to use the same storage in ordered Vulkan graphics passes."""
        if type(graphics) is not bool:
            raise TypeError("graphics must be bool")
        runtime = impl.get_runtime()
        if runtime.prog is None or impl.current_cfg().arch != core.Arch.vulkan:
            raise RuntimeError("TorchVulkanBuffer requires an active Vulkan Program")
        if not hasattr(core, "_TorchVulkanBuffer"):
            raise RuntimeError("Forge must be built with both CUDA and Vulkan")
        import numpy as np
        import torch

        compound = isinstance(dtype, MatrixType)
        scalar_type = dtype.dtype if compound else cook_dtype(dtype)
        element_type = dtype.tensor_type if compound else scalar_type
        scalar = np.dtype(to_numpy_type(scalar_type))
        if scalar.name not in ("int8", "int16", "int32", "int64", "uint8", "uint32", "float16", "float32", "float64"):
            raise ValueError("Unsupported Torch shared scalar type")
        shape = _normalize_shape(shape, "shape")
        elements = dtype.n * dtype.m if compound else 1
        size = math.prod(shape) * elements * scalar.itemsize
        if len(shape) > core.get_max_num_indices() or not 0 < size <= 0x7fffffff:
            raise ValueError("Shared shape exceeds the compact ndarray indexing range or is empty")
        device = torch.device("cuda" if device is None else device)
        if device.type != "cuda":
            raise ValueError("A CUDA device is required")
        self._device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        self._lock = threading.RLock()
        self._active = False
        self._native = self._array = self._tensor = None
        with runtime._graph_execution_runtime_lock, torch.cuda.device(self._device):
            torch.cuda.init()
            # A lazy device guard may leave a fresh thread without a current
            # CUDA context when its target already equals the default ordinal.
            torch.cuda.set_device(self._device)
            array_class = ScalarNdarray
            if compound:
                array_class = VectorNdarray if dtype.ndim == 1 else MatrixNdarray
            array = array_class.__new__(array_class)
            Ndarray.__init__(array)
            if compound:
                array.n = dtype.n
                if dtype.ndim == 2:
                    array.m = dtype.m
                array.layout = core.Layout.AOS
            array.dtype = scalar_type
            array.element_type = element_type
            allocate = core._allocate_vulkan_shared_ndarray
            if graphics:
                array.arr = allocate(runtime.prog, element_type, shape, True)
            else:
                array.arr = allocate(runtime.prog, element_type, shape)
            array.shape = shape
            array._torch_vulkan_graphics = graphics
            array._register_runtime_object()
            self._array = array
            self._native = core._TorchVulkanBuffer(runtime.prog, array.arr, self._device.index)
            try:
                self.device_uuid = self._native.device_uuid
                self._tensor = torch.from_dlpack(self._native.capsule())
                runtime.register_runtime_object(self)
            except BaseException:
                self.close()
                raise

    @property
    def ndarray(self):
        """Use on the Program's compute queue or, for graphics allocations, its ordered graphics passes."""
        with self._lock:
            if self._native is None or self._active:
                raise RuntimeError("Shared buffer is closed or owned by Torch")
            return self._array

    @contextmanager
    def torch_access(self, stream=None):
        """Enqueue CUDA work on the selected stream between Vulkan release/acquire."""
        import torch

        stream = torch.cuda.current_stream(self._device) if stream is None else stream
        if stream.device != self._device:
            raise ValueError("Torch stream belongs to a different CUDA device")
        with self._lock, torch.cuda.stream(stream):
            if self._native is None or self._active:
                raise RuntimeError("Shared buffer is closed or owned by Torch")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Torch Vulkan handoffs require an eager CUDA stream")
            self._native.begin(stream.cuda_stream)
            self._active = True
            try:
                yield self._tensor
            finally:
                if self._native is not None:
                    self._native.end()
                self._active = False

    def close(self):
        with self._lock:
            if self._active:
                raise RuntimeError("Close the Torch access scope before closing the shared buffer")
            self._invalidate_runtime()

    def _invalidate_runtime(self):
        with self._lock:
            if self._native is not None:
                self._array._delete_runtime_ndarray()
                self._native.close()
                self._native = self._tensor = self._array = None

    def __del__(self):
        if getattr(self, "_native", None) is not None:
            self._invalidate_runtime()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def torch_access(buffers, stream=None):
    """Give one eager Torch CUDA stream access to several Vulkan buffers.

    Yields a tuple in input order. One semaphore pair covers all ownership
    barriers in both directions. Join any other CUDA streams before leaving.
    """
    import torch

    buffers = tuple(buffers)
    if not buffers or not all(isinstance(b, TorchVulkanBuffer) for b in buffers):
        raise ValueError("Expected a nonempty sequence of TorchVulkanBuffer objects")
    if len(set(map(id, buffers))) != len(buffers):
        raise ValueError("Each shared buffer must appear only once")
    first = buffers[0]
    stream = torch.cuda.current_stream(first._device) if stream is None else stream
    if any(b._device != stream.device for b in buffers):
        raise ValueError("All buffers and the stream must use the same CUDA device")
    with ExitStack() as locks, torch.cuda.stream(stream):
        for b in sorted(buffers, key=id):
            # Never block while holding a subset of the requested buffers.
            if not b._lock.acquire(blocking=False):
                raise RuntimeError("Shared buffer is busy")
            locks.callback(b._lock.release)
            if b._native is None or b._active:
                raise RuntimeError("Shared buffer is closed or owned by Torch")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Torch Vulkan handoffs require an eager CUDA stream")
        tensors = tuple(b._tensor for b in buffers)
        first._native.begin_group(stream.cuda_stream, [b._native for b in buffers[1:]])
        for b in buffers:
            b._active = True
        try:
            yield tensors
        finally:
            if first._native is not None:
                first._native.end()
            for b in buffers:
                b._active = False
