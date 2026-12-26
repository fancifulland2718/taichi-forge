"""Shared device capabilities and scalar folds for Graph reductions."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._ir import ReductionSemantics
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError


def reduction_backend(dtype, op):
    arch = impl.current_cfg().arch
    if arch in (_ti_core.Arch.x64, _ti_core.Arch.arm64):
        return "cpu"
    if arch == _ti_core.Arch.cuda:
        return "cuda"
    if arch != _ti_core.Arch.vulkan:
        raise TaichiRuntimeError("Graph reductions and scans require CPU, CUDA or Vulkan")
    if dtype in (ti.i64, ti.u64, ti.f64):
        caps = impl.get_runtime().prog.get_device_caps()
        if dtype == ti.f64 and not caps.get("spirv_has_float64"):
            raise TaichiRuntimeError("Vulkan f64 reduction requires shaderFloat64")
        if (dtype != ti.f64 or op != "sum") and not caps.get("spirv_has_int64"):
            raise TaichiRuntimeError("Vulkan 64-bit reduction requires shaderInt64")
    return "vulkan"


def supports_cuda_segments(backend, dtype, op, layout):
    # A block owns each segment. Both the flattened launch range and the
    # final lane or stride past an active item must fit a signed i32 index.
    max_block = 128
    return (
        backend == "cuda"
        and op == "sum"
        and dtype in (ti.i32, ti.u32)
        and layout.num_segments <= (2**31 - 1) // max_block
        and layout.num_items <= 2**31 - max_block
    )


def partition_properties(dtype, op):
    identity, associativity, _, determinism = ReductionSemantics.properties(op, str(dtype))
    if op == "sum" and str(dtype).startswith("f"):
        # Each group folds its own values in index order, without reassociation
        # across groups or any implied bitwise guarantee between devices.
        return identity, "ordered_float_sum", "input_order"
    return identity, associativity, determinism


@lru_cache(maxsize=None)
def _extremum_order(dtype, op):
    floating = dtype in (ti.f32, ti.f64)
    integer = ti.i64 if dtype == ti.f64 else ti.i32
    magnitude = 0x7FFFFFFFFFFFFFFF if dtype == ti.f64 else 0x7FFFFFFF
    infinity = 0x7FF0000000000000 if dtype == ti.f64 else 0x7F800000

    @ti.func
    def order(a, b):
        if ti.static(floating):
            # Order IEEE bits with -0 below +0. Comparisons stay valid under
            # fast math. Ignore NaNs unless the entire input consists of NaNs.
            left = ti.bit_cast(a, integer)
            right = ti.bit_cast(b, integer)
            mask = integer(magnitude)
            lhs = left ^ ti.select(left < 0, mask, integer(0))
            rhs = right ^ ti.select(right < 0, mask, integer(0))
            choose = rhs < lhs if ti.static(op == "min") else rhs > lhs
            return (left & mask) > integer(infinity), (right & mask) <= integer(infinity), choose, lhs == rhs
        else:
            choose = b < a if ti.static(op == "min") else b > a
            return False, True, choose, a == b

    return order


@lru_cache(maxsize=None)
def reduction_combiner(dtype, op):
    order = _extremum_order(dtype, op)

    @ti.func
    def combine(a, b):
        result = a
        if ti.static(op == "sum"):
            result = a + b
        elif ti.static(dtype in (ti.f32, ti.f64)):
            missing, valid, better, _ = order(a, b)
            if missing or (valid and better):
                result = b
        elif ti.static(op == "min"):
            result = ti.min(a, b)
        else:
            result = ti.max(a, b)
        return result

    return combine


@lru_cache(maxsize=None)
def indexed_combiner(dtype, op):
    """Fold value/index pairs. Only the index encodes an absent candidate."""
    order = _extremum_order(dtype, op)

    @ti.func
    def combine(a, ai, b, bi):
        _, valid, better, equal = order(a, b)
        value, index = a, ai
        if bi >= 0 and valid and (ai < 0 or better or (equal and bi < ai)):
            value, index = b, bi
        return value, index

    return combine


@lru_cache(maxsize=None)
def partition_identity(dtype, op):
    identity, _, _ = partition_properties(dtype, op)
    value = float("nan") if identity == "nan" else identity
    # Graph symbols can return a distinct Python wrapper for the same
    # DataType. Literal constructors are recognized by object identity.
    dtype = getattr(ti, str(dtype))

    @ti.func
    def initial():
        return dtype(value)

    return initial
