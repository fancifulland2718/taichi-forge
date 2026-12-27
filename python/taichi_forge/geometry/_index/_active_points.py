"""Dispatch helpers for grouped point prefixes and bounded CSR outputs."""

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from .._core.capabilities import has_f64, has_i64


def bind_array(arrays, name, buf, dtype, shape):
    if not isinstance(buf, ScalarNdarray) or buf.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} scalar ndarray")
    buf._check_runtime()
    if buf.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    for other, bound in arrays.items():
        if _same_ndarray_storage(buf, bound):
            raise ValueError(f"{name} and {other} must not alias")
    arrays[name] = buf


def point_arrays(
    positions, groups, sources, offsets, neighbors, status, workspace, extent, source_extent,
    query, query_extent, upstream_status, workspace_size, *, edge_bytes=4,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device point queries do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan) or not (has_f64() and has_i64()):
        raise TaichiRuntimeError("Device point queries require CPU, CUDA or Vulkan with f64 and i64")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    if not isinstance(positions, ScalarNdarray) or len(positions.shape) != 2:
        raise TypeError("Expected rank-2 scalar positions")
    n, dim = map(int, positions.shape)
    rows = n
    if query is not None:
        if not isinstance(query, tuple) or len(query) != 3:
            raise TypeError("query must be a tuple of positions, groups and source IDs")
        if not isinstance(query[0], ScalarNdarray) or len(query[0].shape) != 2:
            raise TypeError("Expected rank-2 scalar query positions")
        rows = int(query[0].shape[0])
    elif query_extent is not None:
        raise ValueError("query_extent requires an independent query set")
    size = workspace_size(n, dim, query_capacity=rows if query is not None else None)
    capacity = extent.capacity
    if not 0 < edge_bytes * capacity <= 0x7FFFFFFF:
        raise ValueError("Expected positive edge capacity within signed 32-bit byte range")
    arrays = {}

    bind_array(arrays, "positions", positions, ti.f32, (n, dim))
    bind_array(arrays, "groups", groups, ti.i32, (n,))
    bind_array(arrays, "sources", sources, ti.i32, (n,))
    if query is not None:
        bind_array(arrays, "query_positions", query[0], ti.f32, (rows, dim))
        bind_array(arrays, "query_groups", query[1], ti.i32, (rows,))
        bind_array(arrays, "query_sources", query[2], ti.i32, (rows,))
    for name, active, length in (("source_state", source_extent, n), ("query_state", query_extent, rows)):
        if active is not None:
            if not isinstance(active, DeviceExtent):
                raise TypeError(f"{name} must come from a DeviceExtent")
            if active.capacity != length:
                raise ValueError(f"{name} capacity must match its point storage")
            bind_array(arrays, name, active.state, ti.i32, (2,))
    if upstream_status is not None:
        bind_array(arrays, "upstream_status", upstream_status, ti.i32, (1,))
    bind_array(arrays, "offsets", offsets, ti.i32, (rows + 1,))
    bind_array(arrays, "neighbors", neighbors, ti.i32, (capacity,))
    bind_array(arrays, "state", extent.state, ti.i32, (2,))
    bind_array(arrays, "status", status, ti.i32, (1,))
    bind_array(arrays, "workspace", workspace, ti.i32, (size,))
    return arrays, n, dim, rows


@ti.func
def invalid(x):
    bits = ti.bit_cast(x, ti.u32) & ti.u32(0x7FFFFFFF)
    return bits >= ti.u32(0x7F800000) or (bits != 0 and bits < ti.u32(0x00800000))


def point_directory(span):
    """Two heads per slot, then one link per slot. Reset heads before each new use."""

    @ti.func
    def bucket(group, key):
        h = ti.cast(group, ti.u32) * ti.u32(0x9E3779B1)
        for k in ti.static(range(key.n)):
            h = h * ti.u32(16777619) + ti.cast(key[k], ti.u32)
        h = (h ^ (h >> 16)) * ti.u32(0x7FEB352D)
        return ti.cast((h ^ (h >> 15)) % ti.u32(2 * span), ti.i32)

    @ti.func
    def register(g: ti.template(), ids: ti.template(), w: ti.template(), i):
        code = 0
        h = bucket(g[i], ti.Vector([ids[i]]))
        j = w[h]
        while 0 <= j < i:
            if g[i] == g[j] and ids[i] == ids[j]:
                code = 1
            j = w[2 * span + j]
        w[2 * span + i] = w[h]
        w[h] = i
        return code

    return bucket, register


def point_counts(o):
    n = o.n

    @ti.func
    def counts(ss: ti.template(), qs: ti.template()):
        ns, nq = n, o.rows
        if ti.static(o.source_prefix):
            ns = ss[0]
        if ti.static(not o.cross):
            nq = ns
        elif ti.static(o.query_prefix):
            nq = qs[0]
        return ns, nq

    @ti.func
    def input_status(ns, nq, ss: ti.template(), qs: ti.template(), prior: ti.template()):
        code = 0
        if ti.static(o.source_prefix):
            if ss[1] != 0 or ns < 0 or ns > n:
                code = 4
        if ti.static(o.query_prefix):
            if qs[1] != 0 or nq < 0 or nq > o.rows:
                code = 4
        if ti.static(o.chained):
            if prior[0] != 0:
                code = 5
        return code

    return counts, input_status


def csr_prefix(o):
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def prefix(offsets: vector, state: vector, status: vector):
        for writer in range(1):
            total, code = 0, status[0]
            offsets[0] = 0
            if code == 0:
                for i in range(o.rows):
                    count = offsets[i + 1]
                    if count < 0:
                        code = 2
                    elif count > o.capacity - total:
                        if code == 0:
                            code = 3
                    else:
                        total += count
                    offsets[i + 1] = total
            if code != 0:
                total = 0
                for i in range(o.rows):
                    offsets[i + 1] = 0
            state[0], state[1] = total, ti.cast(code != 0, ti.i32)
            status[0] = code

    return prefix
