"""Rebuild bounded, grouped radius rows without a host count or snapshot."""

from dataclasses import dataclass
from functools import lru_cache
import math
from operator import index

import numpy as np
import taichi_forge as ti

from ._active_points import bind_array, csr_prefix, invalid, point_arrays, point_counts, point_directory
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
    if not isinstance(closed, bool) or not isinstance(unordered, bool):
        raise TypeError("closed and unordered must be bools")
    if not 2.0**-30 <= radius <= 2.0**30:
        raise ValueError("Radius outside supported range")
    if query is not None:
        if unordered:
            raise ValueError("unordered is only defined for same-set queries")
        if (radii is None) != (query_radii is None):
            raise ValueError("Provide radii for both sets or neither")
    elif query_radii is not None:
        raise ValueError("query_radii requires an independent query set")
    arrays, n, dim, rows = point_arrays(
        positions, groups, sources, offsets, neighbors, status, workspace, extent, source_extent,
        query, query_extent, upstream_status, device_radius_workspace_size,
    )
    if radii is not None:
        bind_array(arrays, "radii", radii, ti.f32, (n,))
    if query_radii is not None:
        bind_array(arrays, "query_radii", query_radii, ti.f32, (rows,))
    options = _Options(
        n, dim, extent.capacity, float(np.float32(radius)), radii is not None, closed, unordered,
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

    bucket, register = point_directory(span)
    counts, input_status = point_counts(o)
    prefix = csr_prefix(o)

    @ti.func
    def cell(w: ti.template(), i):
        return ti.Vector([w[3 * span + dim * i + k] for k in ti.static(range(dim))])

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
            code |= register(g, ids, w, i)
        return code

    @ti.kernel
    def build(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qids: vector, qr: sizes,
              ss: vector, qs: vector, prior: vector, w: vector, status: vector):
        for writer in range(1):
            ns, nq = counts(ss, qs)
            code = input_status(ns, nq, ss, qs, prior)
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
