"""Gather scalar columns using two independently published device extents."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def columns(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def prepare_gather(sources, indices, outputs, output_extent, status, source_extent, index_extent):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device gather does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device gather requires CPU, CUDA or Vulkan")
    if not all(isinstance(x, DeviceExtent) for x in (source_extent, index_extent, output_extent)):
        raise TypeError("Device gather requires source, index and output DeviceExtent objects")
    n, m = source_extent.capacity, index_extent.capacity
    if not n or not m or output_extent.capacity != m:
        raise ValueError("Device gather requires positive capacities and equal index and output capacities")
    if not sources or len(sources) != len(outputs):
        raise ValueError("Device gather requires the same positive number of source and output columns")

    arrays = dict(
        indices=indices, source_state=source_extent.state, index_state=index_extent.state,
        output_state=output_extent.state, status=status,
    )
    for name, size in (("indices", m), ("status", 1)):
        array = arrays[name]
        if not isinstance(array, ScalarNdarray) or array.dtype != ti.i32 or len(array.shape) != 1:
            raise TypeError(f"Device gather {name} must be a one-dimensional i32 ndarray")
        array._check_runtime()
        if array.shape != (size,):
            raise ValueError(f"Device gather {name} must have length {size}")

    dispatches = [(_validate_kernel(n, m), tuple(arrays))]
    for i, (src, dst) in enumerate(zip(sources, outputs)):
        for name, array, size in ((f"src{i}", src, n), (f"dst{i}", dst, m)):
            if not isinstance(array, ScalarNdarray) or len(array.shape) != 1:
                raise TypeError(f"Device gather {name} must be a one-dimensional scalar ndarray")
            array._check_runtime()
            if array.shape != (size,):
                raise ValueError(f"Device gather {name} must have length {size}")
            arrays[name] = array
        if src.dtype not in (ti.i32, ti.u32, ti.f32, ti.i64, ti.u64, ti.f64) or src.dtype != dst.dtype:
            raise TypeError("Each column pair must share a 32- or 64-bit integer or floating dtype")
        if ti.cfg.arch == ti.vulkan and src.dtype in (ti.i64, ti.u64, ti.f64):
            caps = impl.get_runtime().prog.get_device_caps()
            if not caps.get("spirv_has_int64"):
                raise TaichiRuntimeError("Vulkan 64-bit gather requires shaderInt64 for array storage")
            if src.dtype == ti.f64 and not caps.get("spirv_has_float64"):
                raise TaichiRuntimeError("Vulkan f64 gather requires shaderFloat64")
        dispatches.append((_copy_kernel(src.dtype), (f"src{i}", "indices", f"dst{i}", "output_state")))
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"Device gather {left} and {right} must not alias")
    return dispatches, arrays


@lru_cache(maxsize=128)
def _validate_kernel(source_capacity, index_capacity):
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def validate(indices: vector, source_state: vector, index_state: vector, output_state: vector, status: vector):
        for _ in range(1):
            n, m = ti.device_extent_count(source_state), ti.device_extent_count(index_state)
            error = 0
            if (n < 0 or n > source_capacity or m < 0 or m > index_capacity
                    or ti.device_extent_overflowed(source_state) or ti.device_extent_overflowed(index_state)):
                error = 1
            else:
                for j in range(m):
                    if indices[j] < 0 or indices[j] >= n:
                        error = 2
                        break
            # Publish once for all columns. A negative count produces [0, 1].
            ti.device_extent_publish(output_state, index_capacity, m if error == 0 else -1)
            status[0] = error

    return validate


@lru_cache(maxsize=6)
def _copy_kernel(dtype):
    @ti.kernel
    def copy_column(
        source: ti.types.ndarray(dtype, 1),
        indices: ti.types.ndarray(ti.i32, 1),
        output: ti.types.ndarray(dtype, 1),
        output_state: ti.types.ndarray(ti.i32, 1),
    ):
        for j in output:
            if j < ti.device_extent_count(output_state):
                output[j] = source[indices[j]]
            else:
                output[j] = ti.cast(0, dtype)

    return copy_column


def device_gather(values, indices, output, output_extent, status, *, source_extent, index_extent):
    """Gather one column or matching sequences of scalar columns in index order.

    Supply disjoint 1D ndarrays. All inputs have source_extent.capacity
    elements. The i32 indices, each output and output_extent have the same
    positive capacity as index_extent. The active indices may repeat and
    must each be below the current source count and nonnegative.

    status[0] is 0 for success, 1 for an invalid count or upstream overflow,
    and 2 for an invalid active index. Success zeroes the unused tail.
    Failure zeroes every output column and publishes an overflowed empty
    extent. Keep the bindings and input contents stable through completion.
    """
    dispatches, arrays = prepare_gather(
        columns(values), indices, columns(output), output_extent, status, source_extent, index_extent
    )
    for kernel, arguments in dispatches:
        kernel(*(arrays[name] for name in arguments))
