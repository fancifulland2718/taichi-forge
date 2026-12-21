"""Strict borrowing for ordinary CUDA kernels with Torch-owned storage."""

from contextlib import contextmanager
from functools import lru_cache
from uuid import UUID

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.enums import AutodiffMode
from taichi_forge.lang.matrix import MatrixNdarray, MatrixType, VectorNdarray
from taichi_forge.types import ndarray_type, primitive_types, template
from taichi_forge.types.utils import is_signed

from ._vulkan_cuda import current_cuda_device_uuid


@lru_cache(maxsize=1)
def _device(generation):
    import torch

    target = UUID(bytes=current_cuda_device_uuid())
    for index in range(torch.cuda.device_count()):
        identity = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if identity is not None and UUID(str(identity)) == target:
            return torch.device("cuda", index)
    raise RuntimeError("Torch cannot match the Forge CUDA device UUID")


def capabilities():
    """Describe the borrowing contract without importing Torch or synchronizing."""
    return {
        "provider": "torch_cuda",
        "cuda_backend": impl.current_cfg().arch == _ti_core.Arch.cuda,
        "strict_device_binding": hasattr(_ti_core.KernelLaunchContext, "_set_arg_cuda_array"),
        "requires_at_launch": ("matching_cuda_uuid", "torch_allocator", "compact_tensor"),
        "copy_fallback": False,
        "cuda_graph_capture": False,
    }


def _streams():
    import torch

    runtime = impl.get_runtime()
    if runtime.prog is None or runtime.prog.config().arch != _ti_core.Arch.cuda:
        raise RuntimeError("Torch CUDA borrowing requires ti.init(arch=ti.cuda)")
    if not hasattr(_ti_core.KernelLaunchContext, "_set_arg_cuda_array"):
        raise RuntimeError("The installed Forge extension lacks strict CUDA borrowing")
    if runtime.target_tape is not None or runtime.fwd_mode_manager is not None or runtime.grad_replaced:
        raise RuntimeError("Torch CUDA borrowing does not support Forge automatic differentiation")
    device = _device(impl.runtime_generation())
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f"Set the current Torch device to the Forge device {device}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Torch CUDA borrowing does not support CUDA Graph capture")
    return runtime.prog, device, torch.cuda.current_stream(device), torch.cuda.default_stream(device)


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
        source.wait_stream(target)


@contextmanager
def torch_cuda_access(*tensors):
    """Order a Torch operation between ordinary Forge CUDA submissions.

    Use Torch-owned tensors on the active device. Enqueue all external work
    on the current Torch stream inside the scope. On exit the Forge default
    stream waits for that work, including on exceptions. No host wait.
    """
    import torch

    _, device, current, default = _streams()
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.device != device or tensor.layout != torch.strided:
            raise TypeError(f"Expected strided Torch tensors on {device}")
        tensor.record_stream(current)
        tensor.record_stream(default)
    with _handoff(default, current):
        yield


class _Layout:
    """Per-Kernel, cleared on reset. Never cache pointers or launch contexts."""

    def __init__(self, kernel):
        self.arrays = []
        self.scalars = []
        self.templates = []
        self.keys = {}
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

    def prepare(self, kernel, args, device, default, torch):
        if len(args) != len(kernel.arguments):
            raise TypeError(f"Expected {len(kernel.arguments)} arguments, got {len(args)}")
        signature = []
        for index in self.templates:
            value = args[index]
            if type(value) not in (bool, int, float):
                raise TypeError("Torch batches support only scalar template values")
            signature.append(kernel.mapper._make_cache_key(value))
        bindings = []
        for index, slot, dims in self.arrays:
            value = args[index]
            if isinstance(value, torch.Tensor):
                if value.device != device:
                    raise ValueError(f"Argument {index} must be on {device}")
                if (
                    value.layout != torch.strided
                    or not value.is_contiguous()
                    or value.is_conj()
                    or value.is_neg()
                ):
                    raise BufferError(f"Argument {index} must be a compact, untransformed Torch tensor")
                if value.requires_grad and torch.is_grad_enabled():
                    raise ValueError("Use detached tensors or torch.no_grad() for manual Torch kernels")
                shape = value.shape
                rank = len(shape) - dims
                signature.append((value.dtype, rank, shape[rank:]))
                bindings.append((slot, value, shape[:rank]))
                value.record_stream(default)
            elif isinstance(value, (ScalarNdarray, VectorNdarray, MatrixNdarray)):
                value._check_runtime()
                if value.grad is not None or value._runtime_affine_exemplar or value._graph_runtime_affine_exemplar:
                    raise TypeError("Expected a dense Forge ndarray without gradients")
                signature.append((kernel.mapper._make_cache_key(value.element_type), len(value.shape)))
                bindings.append((slot, value, None))
            else:
                raise TypeError(f"Expected a Torch tensor or Forge ndarray at argument {index}")

        signature = tuple(signature)
        compiled = kernel.compiled_kernels.get(self.keys.get(signature))
        if compiled is None:
            # Compilation may retain its exemplars. A meta tensor provides
            # the same shape/type checks without pinning any training storage.
            examples = list(args)
            for index, _, _ in self.arrays:
                value = args[index]
                if isinstance(value, torch.Tensor):
                    examples[index] = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta")
            key = kernel.ensure_compiled(*examples)
            compiled = kernel.compiled_kernels[key]
            if len(self.keys) >= 8:
                self.keys.clear()
            self.keys[signature] = key
        if kernel.has_print:
            raise TypeError("Torch batches require kernels without print")
        context = compiled.make_launch_context()
        for slot, value, shape in bindings:
            if shape is None:
                context.set_arg_ndarray(slot, value.arr)
            else:
                context._set_arg_cuda_array(slot, value.data_ptr(), value.nbytes, shape)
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
        return compiled, context


def launch_torch_batch(commands):
    """Submit (kernel, positional_args) pairs as one strict CUDA borrow.

    Only ordinary void kernels with compact, Torch-allocated CUDA tensors,
    dense Forge ndarrays and scalar parameters are supported. No conversion,
    implicit differentiation or CUDA Graph capture. Torch callers provide
    ready inputs on their current stream and may consume results there.

    Pointer writes bypass Torch version counters. Keep all bytes needed by
    backward read-only through the last use, including through detached
    aliases and inputs without gradients. Use a separate output if unsure.
    """
    import torch

    # Materialize lazy producers before taking the input event. Keep every
    # argument alive through submission, even for one-shot iterators.
    commands = [(kernel, tuple(args)) for kernel, args in commands]
    if not commands:
        return
    prog, device, caller, default = _streams()
    pending = []
    for function, args in commands:
        if not getattr(function, "_is_wrapped_kernel", False) or function._is_classkernel:
            raise TypeError("Expected a free @ti.kernel function")
        kernel = function._primal
        if kernel.return_type is not None or kernel.autodiff_mode != AutodiffMode.NONE:
            raise TypeError("Torch batches require void primal kernels")
        layout = kernel._torch_batch_layout
        if layout is None:
            layout = kernel._torch_batch_layout = _Layout(kernel)
        pending.append(layout.prepare(kernel, args, device, default, torch))
    config, caps = prog.config(), prog.get_device_caps()
    with _handoff(caller, default):
        for compiled, context in pending:
            prog.compile_and_launch_kernel(config, caps, compiled, context)
