"""Provider-owned fixed-shape FFT postprocessing, built at materialization."""

from functools import lru_cache

from taichi_forge.lang._ndrange import ndrange
from taichi_forge.lang.impl import grouped
from taichi_forge.lang.kernel_impl import kernel
from taichi_forge.types import ndarray
from taichi_forge.types.primitive_types import f32


@lru_cache(maxsize=64)
def output_scale_kernel(shape, scale):
    """Scale every scalar in the plan's compact output, including complex lanes."""

    @kernel
    def apply(output: ndarray(dtype=f32, ndim=len(shape))):
        for index in grouped(ndrange(*shape)):
            output[index] = output[index] * scale

    return apply
