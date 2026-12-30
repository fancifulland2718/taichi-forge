"""Binding checks and whole-frame validation shared by indexed device operations."""

from functools import lru_cache
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray


def record_zero(dtype):
    """Build a typed zero for an entire payload, including unsigned and wide components."""
    axes = tuple(dtype.shape())
    scalar = dtype.element_type() if axes else dtype

    @ti.func
    def zero():
        if ti.static(len(axes) == 0):
            return ti.cast(0, scalar)
        else:
            return ti.Matrix.zero(scalar, *axes)

    return zero


def columns(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def prepare_indexed(sources, indices, outputs, output_extent, status, domain, records, *, scatter_op):
    """Validate M index records referencing a domain of N source or target slots."""
    scatter = scatter_op is not None
    operation = f"Device scatter {scatter_op}" if scatter else "Device gather"
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError(f"{operation} does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError(f"{operation} requires CPU, CUDA or Vulkan")
    if not all(isinstance(x, DeviceExtent) for x in (domain, records, output_extent)):
        raise TypeError(f"{operation} requires two input DeviceExtents and one output DeviceExtent")
    n, m = domain.capacity, records.capacity
    src_size, dst_size = (m, n) if scatter else (n, m)
    if not n or not m or output_extent.capacity != dst_size:
        raise ValueError(f"{operation} requires positive capacities and a matching output extent")
    if not sources or len(sources) != len(outputs):
        raise ValueError(f"{operation} requires the same positive number of source and output columns")

    domain_key, records_key = ("target_state", "contribution_state") if scatter else ("source_state", "index_state")
    arrays = {
        "indices": indices, domain_key: domain.state, records_key: records.state,
        "output_state": output_extent.state, "status": status,
    }
    for name, size in (("indices", m), ("status", 1)):
        array = arrays[name]
        if not isinstance(array, ScalarNdarray) or array.dtype != ti.i32 or len(array.shape) != 1:
            raise TypeError(f"{operation} {name} must be a one-dimensional i32 ndarray")
        array._check_runtime()
        if array.shape != (size,):
            raise ValueError(f"{operation} {name} must have length {size}")

    parallel = m >= 4096 and ti.cfg.arch in (ti.cuda, ti.vulkan)
    dispatches = [(_validate_kernel(n, scatter, parallel), tuple(arrays))]
    for i, (src, dst) in enumerate(zip(sources, outputs)):
        for name, array, size in ((f"src{i}", src, src_size), (f"dst{i}", dst, dst_size)):
            if not isinstance(array, (ScalarNdarray, VectorNdarray, MatrixNdarray)) or len(array.shape) != 1:
                raise TypeError(f"{operation} {name} must be a one-dimensional scalar, vector or matrix ndarray")
            array._check_runtime()
            if array.shape != (size,):
                raise ValueError(f"{operation} {name} must have length {size}")
            arrays[name] = array
        if src.dtype not in (ti.i32, ti.u32, ti.f32, ti.i64, ti.u64, ti.f64):
            raise TypeError(f"{operation} src{i} requires a 32- or 64-bit integer or floating dtype")
        if scatter_op in ("min", "max") and not isinstance(src, ScalarNdarray):
            raise TypeError(f"{operation} src{i} requires scalar elements")
        if src.element_type != dst.element_type:
            raise TypeError(
                f"{operation} src{i} and dst{i} must have matching element types, "
                f"got {src.element_type} and {dst.element_type}"
            )
        if ti.cfg.arch == ti.vulkan and src.dtype in (ti.i64, ti.u64, ti.f64):
            caps = impl.get_runtime().prog.get_device_caps()
            if not caps.get("spirv_has_int64"):
                raise TaichiRuntimeError("Vulkan 64-bit indexed access requires shaderInt64 for array storage")
            if src.dtype == ti.f64 and not caps.get("spirv_has_float64"):
                raise TaichiRuntimeError("Vulkan f64 indexed access requires shaderFloat64")
    for left, right in combinations(arrays, 2):
        if _same_ndarray_storage(arrays[left], arrays[right]):
            raise ValueError(f"{operation} {left} and {right} must not alias")
    return dispatches, arrays


@lru_cache(maxsize=128)
def _validate_kernel(domain_capacity, scatter, parallel):
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def header(domain_state: ti.template(), index_state: ti.template(), index_capacity):
        n, m = ti.device_extent_count(domain_state), ti.device_extent_count(index_state)
        invalid = (n < 0 or n > domain_capacity or m < 0 or m > index_capacity
                   or ti.device_extent_overflowed(domain_state) or ti.device_extent_overflowed(index_state))
        count = n if ti.static(scatter) else m
        return n, m, count, invalid

    @ti.kernel
    def validate(indices: vector, domain_state: vector, index_state: vector, output_state: vector, status: vector):
        index_capacity = indices.shape[0]
        capacity = domain_capacity if ti.static(scatter) else index_capacity
        if ti.static(parallel):
            # Invalid extents take priority. Only active indices are inspected,
            # and publication waits for every worker before any column access.
            n, m, count, invalid = header(domain_state, index_state, index_capacity)
            status[0] = ti.cast(invalid, ti.i32)
            for j in range(ti.select(invalid, 0, m)):
                if indices[j] < 0 or indices[j] >= n:
                    ti.atomic_or(status[0], 2)
            ti.device_extent_publish(output_state, capacity, count if status[0] == 0 else -1)
        else:
            if ti.static(ti.cfg.arch == ti.cpu):
                ti.loop_config(serialize=True)
            for _ in range(1):
                n, m, count, invalid = header(domain_state, index_state, index_capacity)
                error = ti.cast(invalid, ti.i32)
                if not invalid:
                    for j in range(m):
                        if indices[j] < 0 or indices[j] >= n:
                            error = 2
                            break
                ti.device_extent_publish(output_state, capacity, count if error == 0 else -1)
                status[0] = error

    return validate
