"""Indexed vector packing for compact observations, exports and staging."""
import taichi_forge as ti
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template


@func
def pack_vector_rows(values: template(), batch, rows: template(), output: template(), offset, stride):
    """Gather a batch of vector rows into a flat, optionally interleaved output.

    Call from kernel scope. For each index i, store values[batch, rows[i]]
    starting at output[offset + i * stride]. Inputs are a batched vector field
    and a 1D integer array. The caller supplies valid indices, non-overlapping
    ranges, stride >= vector width and sufficient output capacity. Duplicate
    input indices are allowed. No additional allocation or host synchronization.
    """
    for i in range(rows.shape[0]):
        item = values[batch, rows[i]]
        for k in ti.static(range(item.n)):
            output[offset + i * stride + k] = item[k]
