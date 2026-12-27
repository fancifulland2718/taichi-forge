"""Stable groups of complete signed rows, with a CSR member table and inverse."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from ._device_sparse import bind_array


@dataclass(frozen=True)
class _Layout:
    rows: int
    width: int
    groups: int
    members: int
    chained: bool


def prepare_group_rows(keys, unique, offsets, members, inverse, status, extent, group_extent, member_extent,
                       upstream_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Row grouping does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Row grouping requires CPU, CUDA or Vulkan")
    if not all(isinstance(e, DeviceExtent) for e in (extent, group_extent, member_extent)):
        raise TypeError("Provide DeviceExtent objects for input rows, groups and members")
    if not isinstance(keys, ScalarNdarray) or len(keys.shape) != 2:
        raise TypeError("keys must be a rank-2 scalar ndarray")
    n, width = map(int, keys.shape)
    g, c = group_extent.capacity, member_extent.capacity
    if width not in (3, 4) or n != extent.capacity or min(n, g, c) <= 0:
        raise ValueError("Expected three or four columns, positive capacities and matching row extent")
    if 4 * max(n * width, g * width, c) > 0x7FFFFFFF:
        raise ValueError("Group storage exceeds the signed 32-bit byte range")
    arrays = {}
    for name, buf, shape in (
        ("keys", keys, (n, width)), ("unique", unique, (g, width)), ("offsets", offsets, (g + 1,)),
        ("members", members, (c,)), ("inverse", inverse, (n,)), ("status", status, (1,)),
        ("state", extent.state, (2,)), ("group_state", group_extent.state, (2,)),
        ("member_state", member_extent.state, (2,)),
    ):
        bind_array(arrays, name, buf, ti.i32, shape)
    if upstream_status is not None:
        bind_array(arrays, "upstream_status", upstream_status, ti.i32, (1,))
    layout = _Layout(n, width, g, c, upstream_status is not None)
    return _dispatches(layout), arrays, layout


@lru_cache(maxsize=64)
def _dispatches(o):
    matrix = ti.types.ndarray(ti.i32, 2)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def classify(keys: matrix, unique: matrix, offsets: vector, members: vector, inverse: vector,
                 status: vector, state: vector, groups: vector, count: vector, prior: vector):
        for writer in range(1):
            n, size, code = state[0], 0, 0
            if state[1] != 0 or n < 0 or n > o.rows:
                code = 4
            elif n > o.members:
                code = 3
            if ti.static(o.chained):
                if prior[0] != 0:
                    code = 5
            if code == 0:
                # Reuse offsets as heads and members as links. One link per
                # distinct key fits since size <= n <= member capacity.
                for h in range(o.groups):
                    offsets[h] = -1
                for i in range(n):
                    h = ti.u32(2166136261)
                    for k in ti.static(range(o.width)):
                        h = (h ^ ti.cast(keys[i, k], ti.u32)) * ti.u32(16777619)
                    slot = ti.cast((h ^ (h >> 16)) % ti.u32(o.groups), ti.i32)
                    j = offsets[slot]
                    while j >= 0:
                        same = True
                        for k in ti.static(range(o.width)):
                            same = same and keys[i, k] == unique[j, k]
                        if same:
                            break
                        j = members[j]
                    if j < 0:
                        if size == o.groups:
                            code = 3
                            break
                        j = size
                        size += 1
                        for k in ti.static(range(o.width)):
                            unique[j, k] = keys[i, k]
                        members[j] = offsets[slot]
                        offsets[slot] = j
                    inverse[i] = j
            if code == 0:
                # Replace the directory with exclusive row ends. Filling
                # backwards restores starts and preserves input order.
                for j in range(size):
                    offsets[j] = 0
                for i in range(n):
                    offsets[inverse[i]] += 1
                end = 0
                for j in range(size):
                    end += offsets[j]
                    offsets[j] = end
                for t in range(n):
                    i = n - 1 - t
                    j = inverse[i]
                    offsets[j] -= 1
                    members[offsets[j]] = i
            else:
                size, n = 0, 0
            status[0] = code
            groups[0], groups[1] = size, ti.cast(code != 0, ti.i32)
            count[0], count[1] = n, ti.cast(code != 0, ti.i32)

    slots = max(o.rows, o.groups + 1, o.members)

    @ti.kernel
    def finish(unique: matrix, offsets: vector, members: vector, inverse: vector, groups: vector, count: vector):
        for i in range(slots):
            if groups[0] <= i <= o.groups:
                offsets[i] = count[0]
                if i < o.groups:
                    for k in ti.static(range(o.width)):
                        unique[i, k] = 0
            if count[0] <= i < o.members:
                members[i] = -1
            if count[0] <= i < o.rows:
                inverse[i] = -1

    result = ("unique", "offsets", "members", "inverse")
    sizes = ("group_state", "member_state")
    prior = ("upstream_status" if o.chained else "state",)
    return (
        (classify, ("keys",) + result + ("status", "state") + sizes + prior),
        (finish, result + sizes),
    )


def device_group_rows(keys, unique, offsets, members, inverse, status, *, extent, group_extent, member_extent,
                      upstream_status=None):
    """Group the active prefix of three- or four-column i32 keys by first occurrence.

    Use separate DeviceExtent objects for input, unique rows and members.
    Groups and their CSR members are stable. The inverse maps each input row
    to its group. Short storage (3), invalid counts (4) or upstream failure
    (5) clear both outputs and set both overflow flags.
    """
    dispatches, arrays, _ = prepare_group_rows(
        keys, unique, offsets, members, inverse, status, extent, group_extent, member_extent, upstream_status,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
