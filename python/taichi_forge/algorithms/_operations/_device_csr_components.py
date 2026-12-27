"""Undirected components of a changing device CSR edge prefix."""

from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_record_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError


def prepare_components(
    row_offsets, column_indices, labels, component_ids, representatives, status,
    extent, component_extent, vertex_extent, upstream_status,
):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR components do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR components require CPU, CUDA or Vulkan")
    if not all(isinstance(e, DeviceExtent) for e in (extent, component_extent, vertex_extent)):
        raise TypeError("Supply independent DeviceExtents for edges, components and vertices")
    n, edges, groups = vertex_extent.capacity, extent.capacity, component_extent.capacity
    if min(n, edges, groups) <= 0:
        raise ValueError("Component storage requires positive capacities")
    arrays = dict(
        row_offsets=row_offsets, column_indices=column_indices, labels=labels, component_ids=component_ids,
        representatives=representatives, status=status, edge_state=extent.state,
        component_state=component_extent.state, vertex_state=vertex_extent.state,
    )
    if upstream_status is not None:
        arrays["upstream_status"] = upstream_status
    check_record_arrays(arrays, {})
    for key, size in (
        ("row_offsets", n + 1), ("column_indices", edges), ("labels", n), ("component_ids", n),
        ("edge_state", 2), ("component_state", 2), ("vertex_state", 2),
        ("representatives", groups), ("status", 1), ("upstream_status", 1),
    ):
        if key in arrays and arrays[key].shape != (size,):
            raise ValueError(f"{key} must have length {size}")
    ports = tuple(arrays) if upstream_status is not None else (*arrays, "edge_state")
    return _kernel(n, edges, groups, upstream_status is not None), ports, arrays


def _forest():
    @ti.func
    def root(parent: ti.template(), vertex):
        node = vertex
        while parent[node] >= 0:
            node = parent[node]
        return node

    @ti.func
    def join(parent: ti.template(), u, v):
        a = root(parent, u)
        b = root(parent, v)
        if a != b:
            if parent[a] > parent[b]:
                a, b = b, a
            parent[a] = parent[a] + parent[b]
            parent[b] = a

    return root, join


@lru_cache(maxsize=128)
def _kernel(n, edges, groups, chained):
    from taichi_forge.linalg._device_csr_matvec import _csr_index_check

    check = _csr_index_check(n, n, edges)
    index = ti.types.ndarray(ti.i32, 1)

    root, join = _forest()

    @ti.kernel
    def components(
        offsets: index, columns: index, labels: index, ids: index, representatives: index,
        status: index, state: index, component_state: index, vertex_state: index, upstream: index,
    ):
        # One owner for the forest. Roots store negative sizes, all other
        # entries are parent indices. Union by size bounds depth by log2(n).
        for _ in range(1):
            prior = 0
            if ti.static(chained):
                prior = upstream[0]
            code = check(offsets, columns, state, prior)
            count = 0
            if code == 0:
                for i in range(n):
                    labels[i] = -1
                    ids[i] = -1
                for i in range(n):
                    for j in range(offsets[i], offsets[i + 1]):
                        join(labels, i, columns[j])

                # After all unions, the first vertex of a tree in this
                # traversal is its minimum. The root's own ID is also the
                # lookup entry, even if the root is visited much later.
                for i in range(n):
                    r = root(labels, i)
                    if ids[r] < 0:
                        if count == groups:
                            code = 4
                            break
                        ids[r] = count
                        representatives[count] = i
                        count += 1
                    ids[i] = ids[r]

            if code == 0:
                for i in range(n):
                    labels[i] = representatives[ids[i]]
            else:
                count = 0
                for i in range(n):
                    labels[i] = -1
                    ids[i] = -1
            for i in range(count, groups):
                representatives[i] = -1
            ti.device_extent_publish(component_state, groups, count if code == 0 else -1)
            ti.device_extent_publish(vertex_state, n, n if code == 0 else -1)
            status[0] = code

    return components


def device_csr_components(
    row_offsets, column_indices, labels, component_ids, representatives, status,
    *, extent, component_extent, vertex_extent, upstream_status=None,
):
    """Partition fixed vertices using only the current CSR prefix, treating each edge as undirected.

    Supply disjoint one-dimensional i32 ndarrays and three DeviceExtents.
    Input extent counts edges in column_indices. For N=vertex_extent.capacity
    use N+1 offsets and N entries each for labels and component_ids. Supply
    component_extent.capacity representatives. Use positive capacities and
    one entry per status. Keep bindings live and inputs stable until completion.

    On success publish N vertices and the component count. Each label is
    the smallest vertex of its component. IDs index the increasing list of
    representatives, padded with -1. Pass the two output extents and IDs to
    device_scatter_sum and device_gather for per-component operations.

    Status 0 means success, 1 invalid edge count or overflow, 2 invalid
    offsets, 3 invalid endpoint, 4 insufficient component capacity and
    5 upstream failure. Failure sets all three output arrays to -1 and
    publishes two empty, overflowed extents. A valid empty edge list
    instead gives N singleton components.
    """
    kernel, ports, arrays = prepare_components(
        row_offsets, column_indices, labels, component_ids, representatives, status,
        extent, component_extent, vertex_extent, upstream_status,
    )
    kernel(*(arrays[k] for k in ports))
