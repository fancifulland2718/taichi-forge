"""Exact offset lookup on sparse grids with independent row counts."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from ._active_points import bind_array, csr_prefix, point_directory


@dataclass(frozen=True)
class _Layout:
    n: int
    rows: int
    dim: int
    shifts: int
    capacity: int
    chained: bool


def prepare_grid_lookup(sources, queries, shifts, offsets, columns, slots, status, workspace,
                        source_extent, query_extent, extent, upstream_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Grid lookup does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Grid lookup requires CPU, CUDA or Vulkan")
    if not all(isinstance(e, DeviceExtent) for e in (source_extent, query_extent, extent)):
        raise TypeError("Provide DeviceExtent objects for sources, queries and entries")
    if not all(isinstance(a, ScalarNdarray) and len(a.shape) == 2 for a in (sources, queries, shifts)):
        raise TypeError("sources, queries and shifts must be rank-2 scalar ndarrays")
    n, m, c = source_extent.capacity, query_extent.capacity, extent.capacity
    k, dim = map(int, shifts.shape)
    if dim not in (2, 3) or min(n, m, k, c) <= 0:
        raise ValueError("Expected positive capacities and 2D or 3D shifts")
    if 4 * max(n * (dim + 1), m * (dim + 1), k * dim, c) > 0x7FFFFFFF:
        raise ValueError("Grid lookup storage exceeds the signed 32-bit byte range")
    arrays = {}
    for name, buf, shape in (
        ("sources", sources, (n, dim + 1)), ("queries", queries, (m, dim + 1)), ("shifts", shifts, (k, dim)),
        ("offsets", offsets, (m + 1,)), ("columns", columns, (c,)), ("slots", slots, (c,)),
        ("status", status, (1,)), ("workspace", workspace, (3 * n,)),
        ("source_state", source_extent.state, (2,)), ("query_state", query_extent.state, (2,)),
        ("state", extent.state, (2,)),
    ):
        bind_array(arrays, name, buf, ti.i32, shape)
    if upstream_status is not None:
        bind_array(arrays, "upstream_status", upstream_status, ti.i32, (1,))
    layout = _Layout(n, m, dim, k, c, upstream_status is not None)
    return _dispatches(layout), arrays, layout


@lru_cache(maxsize=64)
def _dispatches(o):
    matrix = ti.types.ndarray(ti.i32, 2)
    vector = ti.types.ndarray(ti.i32, 1)
    bucket, _ = point_directory(o.n)

    @ti.func
    def find(src: ti.template(), w: ti.template(), limit, group, cell):
        j = w[bucket(group, cell)]
        result = -1
        while 0 <= j < limit:
            same = src[j, 0] == group
            for d in ti.static(range(o.dim)):
                same = same and src[j, d + 1] == cell[d]
            if same:
                result = j
                break
            j = w[2 * o.n + j]
        return result

    @ti.kernel
    def build(src: matrix, ss: vector, qs: vector, prior: vector, w: vector, status: vector):
        for writer in range(1):
            n, m, code = ss[0], qs[0], 0
            if ss[1] != 0 or qs[1] != 0 or n < 0 or n > o.n or m < 0 or m > o.rows:
                code = 4
            if ti.static(o.chained):
                if prior[0] != 0:
                    code = 5
            if code == 0:
                for h in range(2 * o.n):
                    w[h] = -1
                for i in range(n):
                    cell = ti.Vector([src[i, d + 1] for d in ti.static(range(o.dim))])
                    if find(src, w, i, src[i, 0], cell) >= 0:
                        code = 1
                        break
                    h = bucket(src[i, 0], cell)
                    w[2 * o.n + i] = w[h]
                    w[h] = i
            status[0] = code

    @ti.func
    def lookup(src: ti.template(), q: ti.template(), shifts: ti.template(), w: ti.template(), n, i, k):
        cell = ti.Vector.zero(ti.i32, o.dim)
        overflow = ti.u32(0)
        for d in ti.static(range(o.dim)):
            # Unsigned addition is defined for every bit pattern. A signed
            # result with a sign different from both operands is out of range.
            a = ti.bit_cast(q[i, d + 1], ti.u32)
            b = ti.bit_cast(shifts[k, d], ti.u32)
            total = a + b
            overflow |= (a ^ total) & (b ^ total)
            cell[d] = ti.bit_cast(total, ti.i32)
        j = -1
        if (overflow >> 31) == 0:
            j = find(src, w, n, q[i, 0], cell)
        return j

    @ti.kernel
    def lengths(src: matrix, q: matrix, shifts: matrix, ss: vector, qs: vector, w: vector,
                status: vector, offsets: vector):
        for i in range(o.rows):
            count = 0
            if status[0] == 0 and i < qs[0]:
                for k in range(o.shifts):
                    if lookup(src, q, shifts, w, ss[0], i, k) >= 0:
                        count += 1
            offsets[i + 1] = count

    @ti.kernel
    def emit(src: matrix, q: matrix, shifts: matrix, ss: vector, qs: vector, w: vector,
             status: vector, offsets: vector, columns: vector, slots: vector):
        for i in range(o.rows):
            pos, end = offsets[i], offsets[i + 1]
            if status[0] == 0 and i < qs[0] and 0 <= pos < end <= o.capacity:
                for k in range(o.shifts):
                    j = lookup(src, q, shifts, w, ss[0], i, k)
                    if j >= 0 and pos < end:
                        columns[pos], slots[pos] = j, k
                        pos += 1

    @ti.kernel
    def clear_tail(columns: vector, slots: vector, state: vector):
        for i in range(o.capacity):
            if i >= state[0]:
                columns[i], slots[i] = -1, -1

    active = ("source_state", "query_state")
    prior = ("upstream_status" if o.chained else "source_state",)
    scratch = ("workspace", "status")
    inputs = ("sources", "queries", "shifts") + active + scratch + ("offsets",)
    outputs = ("columns", "slots")
    return (
        (build, ("sources",) + active + prior + scratch),
        (lengths, inputs),
        (csr_prefix(o), ("offsets", "state", "status")),
        (emit, inputs + outputs),
        (clear_tail, outputs + ("state",)),
    )


def device_grid_lookup(sources, queries, shifts, offsets, columns, slots, status, workspace, *,
                       source_extent, query_extent, extent, upstream_status=None):
    """Match (group, query cell + shift) against unique active source rows.

    All arrays are disjoint i32 storage. Provide three workspace elements per
    source slot. Hits retain shift order, including repeated shifts. Overflow
    in any spatial coordinate is a miss. Duplicate sources (1), short output
    (3), invalid counts (4) or upstream failure (5) clear and flag the result.
    """
    dispatches, arrays, _ = prepare_grid_lookup(
        sources, queries, shifts, offsets, columns, slots, status, workspace,
        source_extent, query_extent, extent, upstream_status,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
