"""Rebuild bounded, grouped radius rows without a host count or snapshot."""

from dataclasses import dataclass
from functools import lru_cache
import math
from operator import index

import numpy as np
import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._planning._views import _same_ndarray_storage
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from .._core.capabilities import has_f64, has_i64
from .radius import _compare_radius


@dataclass(frozen=True)
class _Options:
    n: int
    dim: int
    capacity: int
    radius: float
    spheres: bool
    closed: bool
    unordered: bool
    rows: int
    cross: bool
    source_prefix: bool
    query_prefix: bool
    chained: bool


def device_radius_workspace_size(n, dim, *, query_capacity=None):
    """Number of i32 elements for the shared directory and each set's cells."""
    n, dim = index(n), index(dim)
    q = 0 if query_capacity is None else index(query_capacity)
    if n <= 0 or (query_capacity is not None and q <= 0) or dim not in (2, 3):
        raise ValueError("Expected positive capacities and dimension 2 or 3")
    size = 3 * max(n, q) + dim * (n + q)
    if 4 * size > 0x7FFFFFFF:
        raise ValueError("Radius workspace exceeds the signed 32-bit byte range")
    return size


def prepare_radius(
    positions, groups, sources, offsets, neighbors, status, workspace, extent, radius, radii, closed, unordered,
    source_extent, query, query_extent, query_radii, upstream_status,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device radius queries do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan) or not (has_f64() and has_i64()):
        raise TaichiRuntimeError("Device radius queries require CPU, CUDA or Vulkan with f64 and i64")
    if not isinstance(closed, bool) or not isinstance(unordered, bool):
        raise TypeError("closed and unordered must be bools")
    if not 2.0**-30 <= radius <= 2.0**30:
        raise ValueError("Radius outside supported range")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    if not isinstance(positions, ScalarNdarray) or len(positions.shape) != 2:
        raise TypeError("Expected rank-2 scalar positions")
    n, dim = map(int, positions.shape)
    rows = n
    if query is not None:
        if unordered:
            raise ValueError("unordered is only defined for same-set queries")
        if not isinstance(query, tuple) or len(query) != 3:
            raise TypeError("query must be a tuple of positions, groups and source IDs")
        if not isinstance(query[0], ScalarNdarray) or len(query[0].shape) != 2:
            raise TypeError("Expected rank-2 scalar query positions")
        rows = int(query[0].shape[0])
        if (radii is None) != (query_radii is None):
            raise ValueError("Provide radii for both sets or neither")
    elif query_extent is not None or query_radii is not None:
        raise ValueError("query_extent and query_radii require an independent query set")
    size = device_radius_workspace_size(n, dim, query_capacity=rows if query is not None else None)
    capacity = extent.capacity
    if not 0 < 4 * capacity <= 0x7FFFFFFF:
        raise ValueError("Expected positive edge capacity within signed 32-bit byte range")
    arrays = {}

    def bind(name, buf, dtype, shape):
        if not isinstance(buf, ScalarNdarray) or buf.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} scalar ndarray")
        buf._check_runtime()
        if buf.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        for other, bound in arrays.items():
            if _same_ndarray_storage(buf, bound):
                raise ValueError(f"{name} and {other} must not alias")
        arrays[name] = buf

    bind("positions", positions, ti.f32, (n, dim))
    bind("groups", groups, ti.i32, (n,))
    bind("sources", sources, ti.i32, (n,))
    if radii is not None:
        bind("radii", radii, ti.f32, (n,))
    if query is not None:
        bind("query_positions", query[0], ti.f32, (rows, dim))
        bind("query_groups", query[1], ti.i32, (rows,))
        bind("query_sources", query[2], ti.i32, (rows,))
        if query_radii is not None:
            bind("query_radii", query_radii, ti.f32, (rows,))
    for name, active, length in (("source_state", source_extent, n), ("query_state", query_extent, rows)):
        if active is not None:
            if not isinstance(active, DeviceExtent):
                raise TypeError(f"{name} must come from a DeviceExtent")
            if active.capacity != length:
                raise ValueError(f"{name} capacity must match its point storage")
            bind(name, active.state, ti.i32, (2,))
    if upstream_status is not None:
        bind("upstream_status", upstream_status, ti.i32, (1,))
    bind("offsets", offsets, ti.i32, (rows + 1,))
    bind("neighbors", neighbors, ti.i32, (capacity,))
    bind("state", extent.state, ti.i32, (2,))
    bind("status", status, ti.i32, (1,))
    bind("workspace", workspace, ti.i32, (size,))
    options = _Options(
        n, dim, capacity, float(np.float32(radius)), radii is not None, closed, unordered,
        rows, query is not None, source_extent is not None, query_extent is not None, upstream_status is not None,
    )
    return _dispatches(options), arrays, options


@lru_cache(maxsize=64)
def _dispatches(o):
    n, dim = o.n, o.dim
    span = max(n, o.rows)
    query_base = n if o.cross else 0
    width = float(2.0 ** math.ceil(math.log2(o.radius)))
    points = ti.types.ndarray(ti.f32, 2)
    sizes = ti.types.ndarray(ti.f32, 1) if o.spheres else points
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def bucket(group, key):
        h = ti.cast(group, ti.u32) * ti.u32(0x9E3779B1)
        for k in ti.static(range(key.n)):
            h = h * ti.u32(16777619) + ti.cast(key[k], ti.u32)
        h = (h ^ (h >> 16)) * ti.u32(0x7FEB352D)
        return ti.cast((h ^ (h >> 15)) % ti.u32(2 * span), ti.i32)

    @ti.func
    def cell(w: ti.template(), i):
        return ti.Vector([w[3 * span + dim * i + k] for k in ti.static(range(dim))])

    @ti.func
    def invalid(x):
        bits = ti.bit_cast(x, ti.u32) & ti.u32(0x7FFFFFFF)
        return bits >= ti.u32(0x7F800000) or (bits != 0 and bits < ti.u32(0x00800000))

    @ti.func
    def validate(x: ti.template(), g: ti.template(), ids: ti.template(), r: ti.template(),
                 w: ti.template(), base, count):
        # Reset between sets. Identities are local to a group within one set.
        code = 0
        for h in range(2 * span):
            w[h] = -1
        for i in range(count):
            for k in ti.static(range(dim)):
                v = ti.floor(ti.cast(x[i, k], ti.f64) / ti.f64(width))
                if invalid(x[i, k]) or ti.abs(v) >= 2**29:
                    code = 1
                else:
                    w[3 * span + dim * (base + i) + k] = ti.cast(v, ti.i32)
            if ti.static(o.spheres):
                if invalid(r[i]) or r[i] < 0 or r[i] > ti.f32(o.radius * 0.5):
                    code = 1
            h = bucket(g[i], ti.Vector([ids[i]]))
            j = w[h]
            while 0 <= j < i:
                if g[i] == g[j] and ids[i] == ids[j]:
                    code = 1
                j = w[2 * span + j]
            w[2 * span + i] = w[h]
            w[h] = i
        return code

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

    @ti.kernel
    def build(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qids: vector, qr: sizes,
              ss: vector, qs: vector, prior: vector, w: vector, status: vector):
        for writer in range(1):
            ns, nq = counts(ss, qs)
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
            if code == 0:
                code = validate(x, g, ids, r, w, 0, ns)
                if ti.static(o.cross):
                    code |= validate(q, qg, qids, qr, w, query_base, nq)
            # Only sources enter the spatial directory. Reverse insertion
            # preserves increasing input row order within an exact cell.
            if code == 0:
                for h in range(2 * span):
                    w[h] = -1
                for t in range(ns):
                    i = ns - 1 - t
                    h = bucket(g[i], cell(w, i))
                    w[2 * span + i] = w[h]
                    w[h] = i
            status[0] = code

    def make_visit(write):
        @ti.kernel
        def visit(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qr: sizes,
                  ss: vector, qs: vector, w: vector, status: vector, offsets: vector, neighbors: vector):
            for i in range(o.rows):
                ns, nq = counts(ss, qs)
                if ti.static(not write):
                    offsets[i + 1] = 0
                if status[0] == 0 and i < nq:
                    count, unresolved = 0, 0
                    a = ti.Vector([ti.cast(q[i, k], ti.f64) for k in ti.static(range(dim))])
                    for slot in range(3**dim):
                        target = cell(w, query_base + i)
                        for k in ti.static(range(dim)):
                            target[k] += slot // ti.static(3**k) % 3 - 1
                        j = w[bucket(qg[i], target)]
                        while 0 <= j < ns:
                            eligible = ti.static(o.cross) or i != j
                            if ti.static(o.unordered):
                                eligible = ids[i] < ids[j]
                            if eligible and qg[i] == g[j] and (cell(w, j) == target).all():
                                b = ti.Vector([ti.cast(x[j, k], ti.f64) for k in ti.static(range(dim))])
                                ri, rj = ti.f64(o.radius), ti.f64(0.0)
                                if ti.static(o.spheres):
                                    ri, rj = ti.cast(qr[i], ti.f64), ti.cast(r[j], ti.f64)
                                hit, bad = _compare_radius(a, b, ri, rj, ti.f64(2.0**29 / width), o.closed)
                                unresolved |= bad
                                if hit:
                                    if ti.static(write):
                                        start, end = offsets[i], offsets[i + 1]
                                        if 0 <= start <= end <= o.capacity and count < end - start:
                                            neighbors[start + count] = j
                                    count += 1
                            j = w[2 * span + j]
                    if ti.static(not write):
                        offsets[i + 1] = -1 if unresolved else count

        return visit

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

    @ti.kernel
    def clear_tail(neighbors: vector, state: vector):
        for i in range(o.capacity):
            if i >= state[0]:
                neighbors[i] = -1

    # Reuse read-only ports for arguments removed by static specialization.
    source = ("positions", "groups", "sources", "radii" if o.spheres else "positions")
    query = ("query_positions", "query_groups", "query_sources", "query_radii" if o.spheres else "query_positions")
    if not o.cross:
        query = source
    active = ("source_state" if o.source_prefix else "groups", "query_state" if o.query_prefix else "groups")
    chain = ("upstream_status" if o.chained else "groups",)
    scratch = ("workspace", "status")
    inputs = source + query + active + chain + scratch
    rows = source + (query[0], query[1], query[3]) + active + scratch + ("offsets", "neighbors")
    return (
        (build, inputs), (make_visit(False), rows), (prefix, ("offsets", "state", "status")),
        (make_visit(True), rows), (clear_tail, ("neighbors", "state")),
    )


def device_radius(
    positions, groups, sources, offsets, neighbors, status, workspace, *, extent, radius,
    radii=None, closed=True, unordered=False, source_extent=None, query=None, query_extent=None,
    query_radii=None, upstream_status=None,
):
    """Replace a grouped, nonperiodic CSR in input row space on the current device.

    Use compact disjoint arrays and a DeviceExtent matching the neighbor capacity.
    Default to closed directed pairs excluding self. Optional f32 radii replace the
    cutoff by each pair's sum. Unordered pairs belong to the smaller signed ID.
    source_extent restricts the source prefix. For a rectangular table pass
    query=(positions, groups, sources), optionally query_extent and query_radii.
    IDs are local to each group in each set. Cross-set edges include equal IDs.
    Status 1 means invalid input, 2 unresolved boundary, 3 insufficient capacity,
    4 invalid point extent and 5 upstream failure.
    Any failure publishes an empty, flagged extent. A new call rebuilds from scratch.
    """
    dispatches, arrays, _ = prepare_radius(
        positions, groups, sources, offsets, neighbors, status, workspace, extent, radius, radii, closed, unordered,
        source_extent, query, query_extent, query_radii, upstream_status,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
