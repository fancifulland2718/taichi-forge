"""Exact grouped k nearest rows, selected directly into bounded CSR storage."""

from dataclasses import dataclass
from functools import lru_cache
from operator import index

import taichi_forge as ti

from ._active_points import bind_array, csr_prefix, invalid, point_arrays, point_counts, point_directory


@dataclass(frozen=True)
class _Options:
    n: int
    dim: int
    rows: int
    capacity: int
    k: int
    cross: bool
    source_prefix: bool
    query_prefix: bool
    chained: bool


def device_knn_workspace_size(n, dim, *, query_capacity=None):
    """Number of i32 elements for the shared identity and group directory."""
    n, dim = index(n), index(dim)
    rows = n if query_capacity is None else index(query_capacity)
    if min(n, rows) <= 0 or dim not in (2, 3):
        raise ValueError("Expected positive capacities and dimension 2 or 3")
    size = 3 * max(n, rows)
    if 4 * size > 0x7FFFFFFF:
        raise ValueError("Point storage exceeds the signed 32-bit byte range")
    return size


def prepare_knn_rows(
    positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
    extent, k, source_extent, query, query_extent, upstream_status,
):
    if isinstance(k, bool):
        raise TypeError("k must be a positive integer")
    k = index(k)
    if not 1 <= k < 2**30:
        raise ValueError("Expected positive k below 2**30")
    arrays, n, dim, rows = point_arrays(
        positions, groups, sources, offsets, neighbors, status, workspace, extent, source_extent,
        query, query_extent, upstream_status, device_knn_workspace_size, edge_bytes=8,
    )
    bind_array(arrays, "squared_distances", squared_distances, ti.f64, (extent.capacity,))
    options = _Options(
        n, dim, rows, extent.capacity, k, query is not None, source_extent is not None,
        query_extent is not None, upstream_status is not None,
    )
    return _dispatches(options), arrays, options


@lru_cache(maxsize=64)
def _dispatches(o):
    span = max(o.n, o.rows)
    points = ti.types.ndarray(ti.f32, 2)
    vector = ti.types.ndarray(ti.i32, 1)
    distances = ti.types.ndarray(ti.f64, 1)
    bucket, register = point_directory(span)
    counts, input_status = point_counts(o)

    @ti.func
    def validate(x: ti.template(), g: ti.template(), ids: ti.template(), w: ti.template(), count):
        code = 0
        for h in range(2 * span):
            w[h] = -1
        for i in range(count):
            for axis in ti.static(range(o.dim)):
                if invalid(x[i, axis]):
                    code = 1
            code |= register(g, ids, w, i)
        return code

    @ti.func
    def group_bucket(group):
        return bucket(group, ti.Vector([0]))

    @ti.kernel
    def build(x: points, g: vector, ids: vector, q: points, qg: vector, qids: vector,
              ss: vector, qs: vector, prior: vector, w: vector, status: vector):
        for writer in range(1):
            ns, nq = counts(ss, qs)
            code = input_status(ns, nq, ss, qs, prior)
            if code == 0:
                code = validate(x, g, ids, w, ns)
                if ti.static(o.cross):
                    code |= validate(q, qg, qids, w, nq)
            if code == 0:
                for h in range(2 * span):
                    w[h] = -1
                for j in range(ns):
                    h = group_bucket(g[j])
                    w[2 * span + j] = w[h]
                    w[h] = j
            status[0] = code

    @ti.kernel
    def lengths(g: vector, qg: vector, ss: vector, qs: vector, w: vector, status: vector, offsets: vector):
        for i in range(o.rows):
            ns, nq = counts(ss, qs)
            count = 0
            if status[0] == 0 and i < nq:
                j = w[group_bucket(qg[i])]
                while 0 <= j < ns and count < o.k:
                    if g[j] == qg[i] and (ti.static(o.cross) or j != i):
                        count += 1
                    j = w[2 * span + j]
            offsets[i + 1] = count

    @ti.kernel
    def select(x: points, g: vector, ids: vector, q: points, qg: vector, ss: vector, qs: vector,
               w: vector, status: vector, offsets: vector, neighbors: vector, d2: distances):
        for i in range(o.rows):
            ns, nq = counts(ss, qs)
            begin, end = offsets[i], offsets[i + 1]
            if status[0] == 0 and i < nq and 0 <= begin < end <= o.capacity:
                # Only [begin, stop) has been written by this row. Never read a
                # previous frame's slots, even when the row shrinks or moves.
                stop = begin
                j = w[group_bucket(qg[i])]
                while 0 <= j < ns:
                    if g[j] == qg[i] and (ti.static(o.cross) or j != i):
                        distance = ti.f64(0.0)
                        for axis in ti.static(range(o.dim)):
                            dx = ti.cast(q[i, axis], ti.f64) - ti.cast(x[j, axis], ti.f64)
                            distance += dx * dx
                        # Keep visiting the whole group after reaching k. A
                        # later equal-distance row can displace the final ID.
                        slot = stop
                        while slot > begin:
                            prev = neighbors[slot - 1]
                            old = d2[slot - 1]
                            if old < distance or (old == distance and ids[prev] < ids[j]):
                                break
                            if slot < end:
                                neighbors[slot], d2[slot] = prev, old
                            slot -= 1
                        if slot < end:
                            neighbors[slot], d2[slot] = j, distance
                            stop = ti.min(stop + 1, end)
                    j = w[2 * span + j]

    @ti.kernel
    def clear_tail(neighbors: vector, d2: distances, state: vector):
        for i in range(o.capacity):
            if i >= state[0]:
                neighbors[i] = -1
                d2[i] = ti.cast(ti.math.inf, ti.f64)

    source = ("positions", "groups", "sources")
    query = ("query_positions", "query_groups", "query_sources") if o.cross else source
    # Read-only placeholders vanish in the corresponding static specializations.
    active = ("source_state" if o.source_prefix else "groups", "query_state" if o.query_prefix else "groups")
    prior = ("upstream_status" if o.chained else "groups",)
    scratch = ("workspace", "status")
    rows = active + scratch + ("offsets",)
    output = ("neighbors", "squared_distances")
    return (
        (build, source + query + active + prior + scratch),
        (lengths, ("groups", query[1]) + rows),
        (csr_prefix(o), ("offsets", "state", "status")),
        (select, source + query[:2] + rows + output),
        (clear_tail, output + ("state",)),
    )


def device_knn(
    positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
    *, extent, k, source_extent=None, query=None, query_extent=None, upstream_status=None,
):
    """Write up to k neighbors per active row, ordered by (f64 squared distance, signed source ID).

    Use compact disjoint arrays. The output DeviceExtent bounds total edges.
    Same-set searches omit the query row. Pass query=(positions, groups, sources)
    for independent rows with group-local identities. Each optional input extent
    selects an active prefix. Invalid points (1), short edge storage (3), bad
    counts (4) or upstream failure (5) publish an empty flagged table.
    """
    dispatches, arrays, _ = prepare_knn_rows(
        positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
        extent, k, source_extent, query, query_extent, upstream_status,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
