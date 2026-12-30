"""Device checks shared by operations over a mutable partition."""

from taichi_forge.lang.device_extent import device_extent_count, device_extent_overflowed
from taichi_forge.lang.kernel_impl import func
from taichi_forge.lang.ops import atomic_or
from taichi_forge.types.annotations import template


@func
def _partition_header(state: template(), offsets: template(), capacity: template(), groups: template()):
    count = device_extent_count(state)
    error = 0
    if count < 0 or count > capacity or device_extent_overflowed(state):
        error = 1
    elif offsets[0] != 0 or offsets[groups] != count:
        error = 2
    return count, error


@func
def check_partition_parallel(state: template(), offsets: template(), capacity: template(), groups: template(),
                             status: template()):
    """Check all boundaries in a separate task before parallel consumers."""
    count, error = _partition_header(state, offsets, capacity, groups)
    status[0] = error
    # With endpoints 0 and count, monotonicity implies every interior bound.
    # Keep the header error immutable so upstream overflow always takes priority.
    for g in range(groups):
        if offsets[g] > offsets[g + 1]:
            if error == 0:
                atomic_or(status[0], 2)


@func
def check_partition(state: template(), offsets: template(), capacity: template(), groups: template()):
    """Return the raw count and a status before treating any boundary as an address."""
    count, error = _partition_header(state, offsets, capacity, groups)
    if error == 0:
        for g in range(groups):
            if offsets[g] < 0 or offsets[g] > offsets[g + 1] or offsets[g + 1] > count:
                error = 2
    return count, error
