"""Device implementations for complete fixed-layout segmented reductions."""

from taichi_forge.graph._operators._reduction_ops import indexed_combiner, partition_identity, reduction_combiner
from taichi_forge.lang import impl, ops, simt
from taichi_forge.lang.kernel_impl import kernel
from taichi_forge.lang.misc import loop_config
from taichi_forge.types import ndarray_type
from taichi_forge.types.primitive_types import i32, u32


_KERNELS = {}


def reduction_kernel(dtype, segment_count, *, block_dim=0, op="sum", indexed=False):
    """One owner per segment, with optional cooperating CUDA lanes for 32-bit sums."""
    if block_dim and (op != "sum" or dtype not in (i32, u32) or block_dim not in (32, 128)):
        raise ValueError("unsupported segmented reduction kernel topology")
    key = (dtype, int(segment_count), block_dim, op, indexed)
    if key in _KERNELS:
        return _KERNELS[key]

    if indexed:
        if block_dim or op not in ("min", "max"):
            raise ValueError("Indexed segments require the ordered min/max fold")
        select = indexed_combiner(dtype, op)
        initial = partition_identity(dtype, op)

        @kernel
        def reduce(
            values: ndarray_type.ndarray(dtype=dtype, ndim=1),
            offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
            output: ndarray_type.ndarray(dtype=dtype, ndim=1),
            indices: ndarray_type.ndarray(dtype=i32, ndim=1),
        ):
            for segment in range(segment_count):
                best, origin = initial(), i32(-1)
                for index in range(offsets[segment], offsets[segment + 1]):
                    best, origin = select(best, origin, values[index], index)
                output[segment], indices[segment] = best, origin

    elif block_dim == 0 and (op != "sum" or dtype not in (i32, u32)):
        combine = reduction_combiner(dtype, op)
        initial = partition_identity(dtype, op)

        @kernel
        def reduce(
            values: ndarray_type.ndarray(dtype=dtype, ndim=1),
            offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
            output: ndarray_type.ndarray(dtype=dtype, ndim=1),
        ):
            for segment in range(segment_count):
                begin, end = offsets[segment], offsets[segment + 1]
                total = initial()
                if begin < end:
                    total = values[begin]
                    for index in range(begin + 1, end):
                        total = combine(total, values[index])
                output[segment] = total

    elif block_dim == 0:
        # Keep the modular sum loop recognized by CUDA value fusion.
        @kernel
        def reduce(
            values: ndarray_type.ndarray(dtype=dtype, ndim=1),
            offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
            output: ndarray_type.ndarray(dtype=dtype, ndim=1),
        ):
            for segment in range(segment_count):
                total = ops.cast(0, u32)
                for index in range(offsets[segment], offsets[segment + 1]):
                    total += ops.cast(values[index], u32)
                output[segment] = ops.cast(total, dtype)

    else:
        worker_count = int(segment_count) * block_dim
        warp_count = block_dim // 32

        @kernel
        def reduce(
            values: ndarray_type.ndarray(dtype=dtype, ndim=1),
            offsets: ndarray_type.ndarray(dtype=i32, ndim=1),
            output: ndarray_type.ndarray(dtype=dtype, ndim=1),
        ):
            loop_config(block_dim=block_dim)
            for worker in range(worker_count):
                segment = worker // block_dim
                lane = worker % block_dim
                warp_lane = lane % 32
                total = ops.cast(0, u32)
                index = offsets[segment] + lane
                while index < offsets[segment + 1]:
                    total += ops.cast(values[index], u32)
                    index += block_dim
                for shift in impl.static((16, 8, 4, 2, 1)):
                    total += ops.bit_cast(
                        simt.warp.shfl_down_i32(
                            ops.cast(-1, u32), ops.bit_cast(total, i32), shift
                        ),
                        u32,
                    )
                if impl.static(warp_count == 1):
                    if lane == 0:
                        output[segment] = ops.cast(total, dtype)
                else:
                    totals = simt.block.SharedArray((warp_count,), u32)
                    if warp_lane == 0:
                        totals[lane // 32] = total
                    simt.block.sync()
                    if lane == 0:
                        block_total = ops.cast(0, u32)
                        for warp in impl.static(range(warp_count)):
                            block_total += totals[warp]
                        output[segment] = ops.cast(block_total, dtype)
                    simt.block.sync()

    _KERNELS[key] = reduce
    return reduce
