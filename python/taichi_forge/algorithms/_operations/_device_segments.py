"""Device checks shared by operations over a mutable partition."""

from taichi_forge.lang.device_extent import device_extent_count, device_extent_overflowed
from taichi_forge.lang.kernel_impl import func
from taichi_forge.types.annotations import template


@func
def check_partition(state: template(), offsets: template(), capacity: template(), groups: template()):
    """Return the raw count and a status before treating any boundary as an address."""
    count = device_extent_count(state)
    error = 0
    if count < 0 or count > capacity or device_extent_overflowed(state):
        error = 1
    elif offsets[0] != 0 or offsets[groups] != count:
        error = 2
    else:
        for g in range(groups):
            if offsets[g] < 0 or offsets[g] > offsets[g + 1] or offsets[g + 1] > count:
                error = 2
    return count, error
