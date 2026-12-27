"""Convert a moving point prefix to full (group, cell...) rows on device."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from .._core.capabilities import has_f64
from ._active_points import bind_array, cell_coordinate, cell_width, point_directory


@dataclass(frozen=True)
class _Layout:
    n: int
    dim: int
    width: float
    chained: bool


def prepare_voxel_keys(positions, groups, sources, keys, status, workspace, extent, radius, upstream_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Voxel keys do not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan) or not has_f64():
        raise TaichiRuntimeError("Voxel keys require CPU, CUDA or Vulkan with f64 arithmetic")
    if not isinstance(extent, DeviceExtent):
        raise TypeError("extent must be a DeviceExtent")
    if not 2.0**-30 <= radius <= 2.0**30:
        raise ValueError("Radius outside supported range")
    if not isinstance(positions, ScalarNdarray) or len(positions.shape) != 2:
        raise TypeError("Expected rank-2 scalar positions")
    n, dim = map(int, positions.shape)
    if n <= 0 or n != extent.capacity or dim not in (2, 3):
        raise ValueError("Expected 2D or 3D points with matching positive capacity")
    if 4 * (dim + 1) * n > 0x7FFFFFFF:
        raise ValueError("Voxel storage exceeds the signed 32-bit byte range")
    arrays = {}
    bind_array(arrays, "positions", positions, ti.f32, (n, dim))
    bind_array(arrays, "groups", groups, ti.i32, (n,))
    bind_array(arrays, "sources", sources, ti.i32, (n,))
    bind_array(arrays, "keys", keys, ti.i32, (n, dim + 1))
    bind_array(arrays, "status", status, ti.i32, (1,))
    bind_array(arrays, "workspace", workspace, ti.i32, (3 * n,))
    bind_array(arrays, "state", extent.state, ti.i32, (2,))
    if upstream_status is not None:
        bind_array(arrays, "upstream_status", upstream_status, ti.i32, (1,))
    layout = _Layout(n, dim, cell_width(float(np.float32(radius))), upstream_status is not None)
    return _dispatches(layout), arrays, layout


@lru_cache(maxsize=64)
def _dispatches(o):
    _, register = point_directory(o.n)
    points = ti.types.ndarray(ti.f32, 2)
    rows = ti.types.ndarray(ti.i32, 2)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def encode(x: points, group: vector, ids: vector, keys: rows, status: vector, w: vector,
               state: vector, prior: vector):
        for writer in range(1):
            n, code = state[0], 0
            if state[1] != 0 or n < 0 or n > o.n:
                code = 4
            if ti.static(o.chained):
                if prior[0] != 0:
                    code = 5
            if code == 0:
                for h in range(2 * o.n):
                    w[h] = -1
                for i in range(n):
                    code |= register(group, ids, w, i)
                    keys[i, 0] = group[i]
                    for k in ti.static(range(o.dim)):
                        cell, error = cell_coordinate(x[i, k], ti.f64(o.width))
                        code |= error
                        keys[i, k + 1] = cell
            status[0] = code

    @ti.kernel
    def clear(keys: rows, status: vector, state: vector):
        for i in range(o.n):
            if status[0] != 0 or i >= state[0]:
                for k in ti.static(range(o.dim + 1)):
                    keys[i, k] = 0

    prior = "upstream_status" if o.chained else "state"
    return (
        (encode, ("positions", "groups", "sources", "keys", "status", "workspace", "state", prior)),
        (clear, ("keys", "status", "state")),
    )


def device_voxel_keys(positions, groups, sources, keys, status, workspace, *, extent, radius,
                      upstream_status=None):
    """Write (group, cell...) i32 rows using the radius index's power-of-two width.

    Pass the same input extent and this status to algorithms.device_group_rows.
    Provide 3 * capacity i32 scratch entries. Bad active coordinates or IDs
    (1), counts (4) or upstream failure (5) clear all keys.
    """
    dispatches, arrays, _ = prepare_voxel_keys(
        positions, groups, sources, keys, status, workspace, extent, radius, upstream_status,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
