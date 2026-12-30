from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang.expr import make_expr_group
from taichi_forge.lang.util import taichi_scope

_REDUCTIONS = ("reduce_add", "reduce_min", "reduce_max")


def __dir__():
    return sorted(set(globals()).union(_REDUCTIONS))


def __getattr__(name):
    # impl imports SharedArray before the @func decorator is available.
    if name in _REDUCTIONS:
        from . import _block_reduce

        return getattr(_block_reduce, name)
    raise AttributeError(name)


def arch_uses_spv(arch):
    return arch == _ti_core.vulkan or arch == _ti_core.metal or arch == _ti_core.opengl or arch == _ti_core.dx11


def _check_cpu_workgroup_scope(arch):
    if arch in (_ti_core.x64, _ti_core.arm64) and isinstance(impl.get_runtime().compiling_callable, _ti_core.Function):
        if not impl.inside_portable_capture():
            raise ValueError("CPU workgroup operations require the enclosing kernel range. Use an inlined @ti.func.")


def _uses_workgroup_ir(arch):
    if arch in (_ti_core.x64, _ti_core.arm64):
        _check_cpu_workgroup_scope(arch)
        return True
    return arch_uses_spv(arch) or impl.inside_portable_capture()


# Compiler contract for consumers that exchange fields between lanes.
# Applies to newly compiled kernels in a matched Forge installation.
SPIRV_SYNC_STORAGE_BUFFER = True


def sync():
    """Rendezvous all lanes in the workgroup at a uniform control point.

    On Vulkan, publish both shared-memory and storage-buffer writes to
    other lanes of the group. This does not synchronize distinct groups.
    """
    arch = impl.get_runtime().prog.config().arch
    if _uses_workgroup_ir(arch):
        return impl.call_internal("workgroupBarrier", with_runtime_context=False)
    if arch == _ti_core.cuda or arch == _ti_core.amdgpu:
        return impl.call_internal("block_barrier", with_runtime_context=False)
    raise ValueError(f"ti.block.sync is not supported for arch {arch}")


def sync_all_nonzero(predicate):
    arch = impl.get_runtime().prog.config().arch
    if arch == _ti_core.cuda or impl.inside_portable_capture():
        return impl.call_internal("block_barrier_and_i32", predicate, with_runtime_context=False)
    raise ValueError(f"ti.block.sync_all_nonzero is not supported for arch {arch}")


def sync_any_nonzero(predicate):
    arch = impl.get_runtime().prog.config().arch
    if arch == _ti_core.cuda or impl.inside_portable_capture():
        return impl.call_internal("block_barrier_or_i32", predicate, with_runtime_context=False)
    raise ValueError(f"ti.block.sync_any_nonzero is not supported for arch {arch}")


def sync_count_nonzero(predicate):
    arch = impl.get_runtime().prog.config().arch
    if arch == _ti_core.cuda or impl.inside_portable_capture():
        return impl.call_internal("block_barrier_count_i32", predicate, with_runtime_context=False)
    raise ValueError(f"ti.block.sync_count_nonzero is not supported for arch {arch}")


def mem_sync():
    arch = impl.get_runtime().prog.config().arch
    if _uses_workgroup_ir(arch):
        return impl.call_internal("workgroupMemoryBarrier", with_runtime_context=False)
    if arch == _ti_core.cuda:
        return impl.call_internal("block_barrier", with_runtime_context=False)
    raise ValueError(f"ti.block.mem_sync is not supported for arch {arch}")


def thread_idx():
    arch = impl.get_runtime().prog.config().arch
    if arch == _ti_core.cuda or _uses_workgroup_ir(arch):
        return impl.call_internal("localInvocationId", with_runtime_context=False)
    raise ValueError(f"ti.block.thread_idx is not supported for arch {arch}")


def global_thread_idx():
    arch = impl.get_runtime().prog.config().arch
    if _uses_workgroup_ir(arch):
        return impl.call_internal("vkGlobalThreadIdx", with_runtime_context=False)
    if arch == _ti_core.cuda or arch == _ti_core.amdgpu:
        return impl.get_runtime().compiling_callable.ast_builder().insert_thread_idx_expr()
    raise ValueError(f"ti.block.global_thread_idx is not supported for arch {arch}")


class SharedArray:
    """Block-local shared memory for a parallel Taichi range-for loop.

    Construct the array inside the range-for body. Each workgroup has its own
    allocation. A unified AOT consumer can bind a declared model dimension
    for the shape at prepare time. On x64 the allocation belongs to a logical
    group of lanes executed by one worker. Its lifetime is limited to that
    group's execution of the loop.
    """

    _is_taichi_class = True

    def __init__(self, shape, dtype):
        _check_cpu_workgroup_scope(impl.get_runtime().prog.config().arch)
        if isinstance(shape, impl.Expr):
            shape = (shape,)
        self._model_allocation = None
        if isinstance(shape, (tuple, list)) and any(isinstance(size, impl.Expr) for size in shape):
            deployment = getattr(impl.get_runtime().current_kernel, "_deployment_context", None)
            if deployment is None:
                raise ValueError("Model-sized SharedArray requires AOT model dimensions")
            self._model_allocation = deployment.shared_array(dtype, shape)
            self.shape, self.dtype = tuple(shape), dtype
            return
        if isinstance(shape, int):
            self.shape = (shape,)
        elif (isinstance(shape, tuple) or isinstance(shape, list)) and all(isinstance(s, int) for s in shape):
            self.shape = shape
        else:
            raise ValueError(
                f"ti.simt.block.shared_array shape must be an integer or a tuple of integers, but got {shape}"
            )
        if isinstance(dtype, impl.MatrixType):
            dtype = dtype.tensor_type
        self.dtype = dtype
        self.shared_array_proxy = impl.expr_init_shared_array(self.shape, dtype)

    @taichi_scope
    def subscript(self, *indices):
        if self._model_allocation is not None:
            if len(indices) != len(self.shape):
                raise IndexError("SharedArray requires one scalar index per dimension")
            offset = 0
            for size, index in zip(self.shape, indices):
                offset = offset * size + index
            return impl.Expr(_ti_core.make_dynamic_shared_ptr_expr(
                self._model_allocation, self.dtype, make_expr_group(*self.shape),
                impl.Expr(offset).ptr, _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())))
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        return impl.Expr(
            ast_builder.expr_subscript(
                self.shared_array_proxy,
                make_expr_group(*indices),
                _ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
            )
        )
