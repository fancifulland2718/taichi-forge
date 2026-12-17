"""Field fill shared by matrix and scalar fields."""

import functools

import numpy as np
from taichi_forge.lang.impl import grouped
from taichi_forge.lang.kernel_impl import func, kernel
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types.annotations import template
from taichi_forge.types.compound_types import matrix, vector
from taichi_forge.types.primitive_types import f64, i64, u64


# The kernel argument binder uses the canonical primitive annotations.
_WIDE_DTYPES = {dtype: dtype for dtype in (f64, i64, u64)}


@functools.lru_cache(maxsize=None)
def _wide_fill_kernel(dtype, shape):
    value_type = dtype
    if len(shape) == 1:
        value_type = vector(shape[0], dtype)
    elif len(shape) == 2:
        value_type = matrix(*shape, dtype)

    @kernel
    def fill(field: template(), value: value_type):
        for I in grouped(field):
            field[I] = value

    return fill


def try_wide_fill(field, value):
    # Casting a template literal inside the kernel is too late: the default
    # integer / float type has already narrowed it. Bind one typed value or
    # one element, never a field-sized temporary or a per-value specialization.
    dtype = _WIDE_DTYPES.get(field.dtype)
    if dtype is None:
        return False
    value = np.asarray(value, dtype=to_numpy_type(dtype))
    _wide_fill_kernel(dtype, value.shape)(field, value if value.ndim else value.item())
    return True


@func
def field_fill_taichi_scope(F: template(), val: template()):
    for I in grouped(F):
        F[I] = val
