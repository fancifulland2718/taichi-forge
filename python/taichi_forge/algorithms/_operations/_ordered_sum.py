"""Explicit, input-ordered f64 accumulation for scalar ndarrays."""

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._grouped_reduce import GroupedReduceWorkspace, ScatterAddWorkspace
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.algorithms._planning._workspaces import _get_default_workspace
from taichi_forge.graph._operators._keyed_kernels import keyed_kernels
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError


def ordered_sum_stages(kind, args, workspace, *, op="sum"):
    """Check all bindings before returning any work, including the group clear."""
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Ordered accumulation does not support automatic differentiation")
    if op != "sum":
        raise ValueError("Ordered accumulation requires op='sum'")
    grouped = kind == "grouped_reduce"
    if grouped:
        keys, values, output = args
        workspace_type = GroupedReduceWorkspace
    else:
        values, keys, output = args
        workspace_type = ScatterAddWorkspace
    if workspace is not None and type(workspace) is not workspace_type:
        raise TypeError(f"Ordered {kind} requires a {workspace_type.__name__}")
    for array, dtype in ((keys, ti.i32), (values, ti.f64), (output, ti.f64)):
        if type(array) is not ScalarNdarray or array.dtype != dtype or len(array.shape) != 1:
            raise TypeError("Ordered accumulation requires 1D i32 key and f64 value/output scalar ndarrays")
        array._check_runtime()
    n, groups = int(keys.shape[0]), int(output.shape[0])
    if values.shape != keys.shape or not 0 <= n < 2**31 or not 0 < groups < 2**31:
        raise ValueError("Ordered accumulation requires matching input lengths and a positive output length")
    if any(_same_ndarray_storage(src, output) for src in (keys, values)):
        raise ValueError("Ordered accumulation output must not alias either input")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Ordered accumulation requires CPU, CUDA or Vulkan")
    if ti.cfg.arch == ti.vulkan:
        caps = impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            raise TaichiRuntimeError("Ordered f64 accumulation requires shaderFloat64 and shaderInt64 on Vulkan")
    if workspace is None:
        workspace = _get_default_workspace(
            kind, args, (kind, "ordered", n, groups), lambda: workspace_type(max_items=n, max_groups=groups)
        )
    workspace.check_shape(n, groups)
    clear, add = keyed_kernels(ti.f64, "sum", n, groups)
    stages = [(clear, (output,))] if grouped else []
    if n:
        stages.append((add, (keys, values, output)))
    return workspace, stages


def run_ordered_sum(kind, args, workspace, *, op="sum"):
    workspace, stages = ordered_sum_stages(kind, args, workspace, op=op)
    for kernel, arguments in stages:
        kernel(*arguments)
    return workspace
