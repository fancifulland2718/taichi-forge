"""Rebuild bounded, grouped radius rows without a host count or snapshot."""

from dataclasses import dataclass
from functools import lru_cache
from operator import index

import numpy as np
import taichi_forge as ti

from ._active_points import (
    bind_array, cell_coordinate, cell_width, csr_prefix, invalid, point_arrays, point_counts, point_directory,
)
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

    @property
    def row_slots(self):
        # Avoid extra work for tiny directories and very sparse overallocated
        # tables whose long unused tails are better cleared per edge.
        if self.rows >= 512 and self.rows <= self.capacity <= 64 * self.rows:
            return self.capacity // self.rows
        return 0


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
    source_extent, query, query_extent, query_radii, upstream_status, squared_distances=None,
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
        edge_bytes=8 if squared_distances is not None else 4,
    )
    if squared_distances is not None:
        bind_array(arrays, "squared_distances", squared_distances, ti.f64, (extent.capacity,))
    if radii is not None:
        bind_array(arrays, "radii", radii, ti.f32, (n,))
    if query_radii is not None:
        bind_array(arrays, "query_radii", query_radii, ti.f32, (rows,))
    options = _Options(
        n, dim, extent.capacity, float(np.float32(radius)), radii is not None, closed, unordered,
        rows, query is not None, source_extent is not None, query_extent is not None, upstream_status is not None,
    )
    parallel = max(n, rows) >= 512 and ti.cfg.arch in (ti.cuda, ti.vulkan)
    plain, with_distances = _dispatches(options, parallel)
    return (plain if squared_distances is None else with_distances), arrays, options


@lru_cache(maxsize=64)
def _dispatches(o, parallel):
    n, dim = o.n, o.dim
    span = max(n, o.rows)
    query_base = n if o.cross else 0
    width = cell_width(o.radius)
    points = ti.types.ndarray(ti.f32, 2)
    sizes = ti.types.ndarray(ti.f32, 1) if o.spheres else points
    vector = ti.types.ndarray(ti.i32, 1)
    distances = ti.types.ndarray(ti.f64, 1)

    bucket, register = point_directory(span)
    counts, input_status = point_counts(o)
    prefix = csr_prefix(o)

    @ti.func
    def cell(w: ti.template(), i):
        return ti.Vector([w[3 * span + dim * i + k] for k in ti.static(range(dim))])

    # Bit 0 is the validation error. Bits 1 and 2 request exact
    # per-group ID checks for sets that are not strictly increasing.
    check_source, check_query = 2, 4

    @ti.func
    def locate(x: ti.template(), r: ti.template(), w: ti.template(), base, i):
        code = 0
        for k in ti.static(range(dim)):
            cell_id, error = cell_coordinate(x[i, k], ti.f64(width))
            code |= error
            w[3 * span + dim * (base + i) + k] = cell_id
        if ti.static(o.spheres):
            if invalid(r[i]) or r[i] < 0 or r[i] > ti.f32(o.radius * 0.5):
                code = 1
        return code

    @ti.func
    def validate(x: ti.template(), g: ti.template(), ids: ti.template(), r: ti.template(),
                 w: ti.template(), base, count, check_ids):
        # IDs are local to each group. Strictly increasing IDs are
        # necessarily unique, even without consulting the groups.
        code = 0
        if check_ids:
            # Parallel preparation has already cleared the source heads.
            if ti.static(not parallel) or base != 0:
                for h in range(2 * span):
                    w[h] = -1
            for i in range(count):
                if ti.static(not parallel):
                    code |= locate(x, r, w, base, i)
                code |= register(g, ids, w, i)
        return code

    @ti.kernel
    def build(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qids: vector, qr: sizes,
              ss: vector, qs: vector, prior: vector, w: vector, status: vector):
        if ti.static(parallel):
            # The first link is scratch until the directory is built.
            for h in range(2 * span):
                w[h] = -1
                if h == 0:
                    w[2 * span] = 0
            for i in range(span):
                ns, nq = counts(ss, qs)
                if input_status(ns, nq, ss, qs, prior) == 0:
                    flags = 0
                    if i < ns:
                        flags |= locate(x, r, w, 0, i)
                        if i > 0:
                            if ids[i] <= ids[i - 1]:
                                flags |= check_source
                    if ti.static(o.cross):
                        if i < nq:
                            flags |= locate(q, qr, w, query_base, i)
                            if i > 0:
                                if qids[i] <= qids[i - 1]:
                                    flags |= check_query
                    if flags:
                        ti.atomic_or(w[2 * span], flags)
        for writer in range(1):
            ns, nq = counts(ss, qs)
            code = input_status(ns, nq, ss, qs, prior)
            flags = check_source | check_query
            if ti.static(parallel):
                flags = w[2 * span]
            if code == 0:
                code = flags & 1
                code |= validate(x, g, ids, r, w, 0, ns, flags & check_source)
                if ti.static(o.cross):
                    code |= validate(q, qg, qids, qr, w, query_base, nq, flags & check_query)
            # Only sources enter the spatial directory. Reverse insertion
            # preserves increasing input row order within an exact cell.
            if code == 0:
                if flags & (check_source | check_query):
                    for h in range(2 * span):
                        w[h] = -1
                for t in range(ns):
                    i = ns - 1 - t
                    h = bucket(g[i], cell(w, i))
                    w[2 * span + i] = w[h]
                    w[h] = i
            status[0] = code

    # During counting the distance buffer is free. Stage one column of
    # neighbor IDs per slot across the rows. IDs fit exactly in f64.
    slots = o.row_slots
    cache_rows = slots > 0

    def make_visit(write, emit_distances=False):
        @ti.func
        def visit_rows(x: ti.template(), g: ti.template(), ids: ti.template(), r: ti.template(),
                       q: ti.template(), qg: ti.template(), qr: ti.template(), ss: ti.template(), qs: ti.template(),
                       w: ti.template(), status: ti.template(), offsets: ti.template(), neighbors: ti.template(),
                       d2: ti.template()):
            for i in range(o.rows):
                ns, nq = counts(ss, qs)
                if ti.static(not write):
                    offsets[i + 1] = 0
                if status[0] == 0 and i < nq:
                    start, end = 0, 0
                    if ti.static(write):
                        # The count pass already checked every candidate,
                        # including unresolved boundaries after the last hit.
                        start, end = offsets[i], offsets[i + 1]
                        if start < 0 or start >= end or end > o.capacity:
                            continue
                        if ti.static(emit_distances and cache_rows):
                            if end - start <= slots:
                                for k in range(end - start):
                                    neighbors[start + k] = ti.cast(d2[k * o.rows + i], ti.i32)
                                continue
                    count, unresolved = 0, 0
                    group = qg[i]
                    origin = cell(w, query_base + i)
                    a = ti.Vector([ti.cast(q[i, k], ti.f64) for k in ti.static(range(dim))])
                    ri = ti.f64(o.radius)
                    if ti.static(o.spheres):
                        ri = ti.cast(qr[i], ti.f64)
                    for slot in range(3**dim):
                        target = origin
                        for k in ti.static(range(dim)):
                            target[k] += slot // ti.static(3**k) % 3 - 1
                        j = w[bucket(group, target)]
                        while 0 <= j < ns:
                            eligible = ti.static(o.cross) or i != j
                            if ti.static(o.unordered):
                                eligible = ids[i] < ids[j]
                            if eligible and group == g[j] and (cell(w, j) == target).all():
                                b = ti.Vector([ti.cast(x[j, k], ti.f64) for k in ti.static(range(dim))])
                                rj = ti.f64(0.0)
                                if ti.static(o.spheres):
                                    rj = ti.cast(r[j], ti.f64)
                                hit, bad, distance2 = _compare_radius(a, b, ri, rj, ti.f64(2.0**29 / width), o.closed)
                                unresolved |= bad
                                if hit:
                                    if ti.static(write):
                                        neighbors[start + count] = j
                                        if ti.static(emit_distances and not cache_rows):
                                            d2[start + count] = distance2
                                    elif ti.static(emit_distances and cache_rows):
                                        if count < slots:
                                            d2[count * o.rows + i] = ti.cast(j, ti.f64)
                                    count += 1
                                    if ti.static(write):
                                        if count == end - start:
                                            break
                            j = w[2 * span + j]
                        if ti.static(write):
                            if count == end - start:
                                break
                    if ti.static(not write):
                        offsets[i + 1] = -1 if unresolved else count

        if emit_distances:
            @ti.kernel
            def visit_d2(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qr: sizes,
                         ss: vector, qs: vector, w: vector, status: vector, offsets: vector, neighbors: vector,
                         d2: distances):
                visit_rows(x, g, ids, r, q, qg, qr, ss, qs, w, status, offsets, neighbors, d2)

            return visit_d2

        @ti.kernel
        def visit(x: points, g: vector, ids: vector, r: sizes, q: points, qg: vector, qr: sizes,
                  ss: vector, qs: vector, w: vector, status: vector, offsets: vector, neighbors: vector):
            visit_rows(x, g, ids, r, q, qg, qr, ss, qs, w, status, offsets, neighbors, neighbors)

        return visit

    @ti.kernel
    def finish_d2(x: points, q: points, offsets: vector, neighbors: vector, d2: distances, state: vector):
        # All staged IDs have now been consumed, including overflow rows
        # rebuilt by the ordinary write pass. Publish the final CSR order.
        for i in range(o.rows):
            if offsets[i] < offsets[i + 1]:
                a = ti.Vector([ti.cast(q[i, k], ti.f64) for k in ti.static(range(dim))])
                for edge in range(offsets[i], offsets[i + 1]):
                    j = neighbors[edge]
                    b = ti.Vector([ti.cast(x[j, k], ti.f64) for k in ti.static(range(dim))])
                    d2[edge] = (a - b).norm_sqr()
            edge = state[0] + i
            while edge < o.capacity:
                neighbors[edge] = -1
                d2[edge] = ti.cast(ti.math.inf, ti.f64)
                edge += o.rows

    @ti.kernel
    def clear_tail_d2(neighbors: vector, d2: distances, state: vector):
        for i in range(o.capacity):
            if i >= state[0]:
                neighbors[i] = -1
                d2[i] = ti.cast(ti.math.inf, ti.f64)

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
    # All variants use the same acceptance predicate and checked prefix.
    common = ((build, inputs), (make_visit(False), rows), (prefix, ("offsets", "state", "status")))
    plain = common + ((make_visit(True), rows), (clear_tail, ("neighbors", "state")))
    if cache_rows:
        distance_rows = rows + ("squared_distances",)
        return plain, (
            common[0], (make_visit(False, True), distance_rows), common[2],
            (make_visit(True, True), distance_rows),
            (finish_d2, (source[0], query[0], "offsets", "neighbors", "squared_distances", "state")),
        )
    with_distances = common + (
        (make_visit(True, emit_distances=True), rows + ("squared_distances",)),
        (clear_tail_d2, ("neighbors", "squared_distances", "state")),
    )
    return plain, with_distances


def device_radius(
    positions, groups, sources, offsets, neighbors, status, workspace, *, extent, radius,
    radii=None, closed=True, unordered=False, source_extent=None, query=None, query_extent=None,
    query_radii=None, upstream_status=None, squared_distances=None,
):
    """Replace a grouped, nonperiodic CSR in input row space on the current device.

    Use compact disjoint arrays and a DeviceExtent matching the neighbor capacity.
    Default to closed directed pairs excluding self. Optional f32 radii replace the
    cutoff by each pair's sum. Unordered pairs belong to the smaller signed ID.
    source_extent restricts the source prefix. For a rectangular table pass
    query=(positions, groups, sources), optionally query_extent and query_radii.
    IDs are local to each group in each set. Cross-set edges include equal IDs.
    Optional squared_distances is a disjoint f64 array of neighbor capacity.
    It receives squared center distances in CSR order and +inf in unused
    slots (all slots on failure). It does not change membership or ordering.
    Status 1 means invalid input, 2 unresolved boundary, 3 insufficient capacity,
    4 invalid point extent and 5 upstream failure.
    Any failure publishes an empty, flagged extent. A new call rebuilds from scratch.
    """
    dispatches, arrays, _ = prepare_radius(
        positions, groups, sources, offsets, neighbors, status, workspace, extent, radius, radii, closed, unordered,
        source_extent, query, query_extent, query_radii, upstream_status, squared_distances,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
