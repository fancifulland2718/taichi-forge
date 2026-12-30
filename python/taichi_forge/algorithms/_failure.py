"""First failure in a stream of ordered device updates."""

from taichi_forge.lang.kernel_impl import func
from taichi_forge.types import template


@func
def device_record_failure(
    state: template(), sample: template(), step, index, reason, value, count=1,
):
    """Record a reduced batch of failures from one writer, after the producing loop.

    Zero-initialize five signed integers and a scalar sample. The state holds
    pending count, first step, first index, first reason and lifetime count.
    All counts and metadata must fit the chosen integer type. Pass the exact
    number of failures in this batch and the first one's metadata and value.
    """
    if count > 0:
        if state[0] == 0:
            state[1] = step
            state[2] = index
            state[3] = reason
            sample[None] = value
        state[0] = state[0] + count
        state[4] = state[4] + count


@func
def device_acknowledge_failure(state: template(), sample: template(), observed):
    """Clear only the exact pending batch identified by its lifetime count.

    Use the same ordered single writer as device_record_failure. Return zero
    for stale or repeated acknowledgements, including after the next failure.
    """
    cleared = 0
    if state[0] > 0 and state[4] == observed:
        state[0] = 0
        state[1] = 0
        state[2] = 0
        state[3] = 0
        sample[None] = 0
        cleared = 1
    return cleared
