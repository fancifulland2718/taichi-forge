"""Exact self queries over grouped point rows, independent of spatial bins."""

from operator import index
from typing import NamedTuple

import numpy as np
import taichi_forge as ti

from .._core.capabilities import has_f64
from .._core.topology import _frozen, _inverse
from .point_rows import point_rows


class _Neighbors(NamedTuple):
    rows: np.ndarray
    squared_distances: np.ndarray
    counts: np.ndarray
    method: str


@ti.kernel
def _search(
    x: ti.types.ndarray(ti.f32, 2),
    source: ti.types.ndarray(ti.i32, 1),
    group: ti.types.ndarray(ti.i32, 1),
    offsets: ti.types.ndarray(ti.i32, 1),
    members: ti.types.ndarray(ti.i32, 1),
    queries: ti.types.ndarray(ti.i32, 1),
    rows: ti.types.ndarray(ti.i32, 2),
    distance: ti.types.ndarray(ti.f64, 2),
    dim: ti.template(),
):
    # Each lane owns one sorted output prefix. After visiting a member
    # the prefix contains the best min(k, seen) eligible rows so far.
    for q in range(queries.shape[0]):
        i = queries[q]
        g = group[i]
        count, k = 0, rows.shape[1]
        for pos in range(offsets[g], offsets[g + 1]):
            j = members[pos]
            if j != i:
                d2 = ti.f64(0.0)
                for axis in ti.static(range(dim)):
                    dx = ti.cast(x[i, axis], ti.f64) - ti.cast(x[j, axis], ti.f64)
                    d2 += dx * dx
                slot = count
                while slot > 0:
                    prev = rows[q, slot - 1]
                    old = distance[q, slot - 1]
                    if old < d2 or (old == d2 and source[prev] < source[j]):
                        break
                    if slot < k:
                        rows[q, slot] = prev
                        distance[q, slot] = old
                    slot -= 1
                if slot < k:
                    rows[q, slot] = j
                    distance[q, slot] = d2
                    count = ti.min(count + 1, k)


def _host_search(x, source, group, offsets, members, queries, rows, distance):
    # Keep one group's distances at a time, even for all-row queries.
    x = x.astype(np.float64)
    for q, i in enumerate(queries):
        g = group[i]
        candidates = members[offsets[g] : offsets[g + 1]]
        candidates = candidates[candidates != i]
        delta = x[candidates] - x[i]
        d2 = (delta * delta).sum(axis=1)
        best = np.lexsort((source[candidates], d2))[: rows.shape[1]]
        rows[q, : len(best)] = candidates[best]
        distance[q, : len(best)] = d2[best]


def knn(positions, groups, sources, k, *, query_rows=None, method="auto"):
    """Find the k closest other rows in each query's group.

    Pass normal finite or zero f32 coordinates (N by 2 or 3) and signed
    i32 group and source vectors. Sources must be unique within each group.
    Query all rows by default, or a vector of input row indices in any order.
    Exhaust the group and order by (f64 squared distance, signed source ID).
    Coincident rows with different IDs are eligible. No radius cutoff.

    Return read-only host rows and squared_distances of shape (Q, k).
    Only the first counts[q] entries are valid. Missing entries are -1 and
    +inf. The method reports 'device' for the active f64 CPU/CUDA/Vulkan
    kernel or 'host' for NumPy. A forced device method never falls back.
    """
    p, g, s = point_rows(positions, groups, sources)
    k = index(k)
    if query_rows is None:
        queries = np.arange(len(p), dtype=np.int32)
    else:
        queries = np.asarray(query_rows)
        if queries.ndim != 1 or queries.dtype.kind not in "iu" or np.any(queries < 0) or np.any(queries >= len(p)):
            raise ValueError("expected valid input row indices")
        queries = np.ascontiguousarray(queries, dtype=np.int32)
    if k < 1 or k >= 2**30 or len(queries) * k >= 2**30:
        raise ValueError("expected positive k and bounded output size")
    if method not in ("auto", "host", "device"):
        raise ValueError("expected auto, host or device")
    if method != "host":
        available = ti.cfg is not None and ti.cfg.arch in (ti.cpu, ti.cuda, ti.vulkan) and has_f64()
        if method == "device" and not available:
            raise RuntimeError("knn requires an initialized f64 CPU, CUDA or Vulkan device")
        method = "device" if available else "host"

    # Compact signed labels once. The final member of the group is the
    # stopping condition, including when the kth distance has ties.
    labels, group = np.unique(g, return_inverse=True)
    group = group.ravel().astype(np.int32)
    offsets, members = _inverse(group, len(labels))
    offsets = offsets.astype(np.int32)
    counts = np.minimum(np.diff(offsets)[group[queries]] - 1, k).astype(np.int32)
    rows = np.full((len(queries), k), -1, dtype=np.int32)
    distance = np.full(rows.shape, np.inf, dtype=np.float64)
    if len(queries):
        if method == "device":
            _search(
                np.ascontiguousarray(p),
                np.ascontiguousarray(s),
                group,
                offsets,
                members,
                queries,
                rows,
                distance,
                p.shape[1],
            )
        else:
            _host_search(p, s, group, offsets, members, queries, rows, distance)
    return _Neighbors(_frozen(rows), _frozen(distance), _frozen(counts), method)
