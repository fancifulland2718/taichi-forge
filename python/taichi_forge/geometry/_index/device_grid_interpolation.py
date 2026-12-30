"""Sparse grid interpolation from split cell coordinates and a device count."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError

from ._active_points import bind_array, invalid, point_directory


@dataclass(frozen=True)
class _Layout:
    n: int
    nodes: int
    dim: int
    basis: str
    capacity: int
    chained: bool
    gradients: bool


def prepare_grid_interpolation(cells, fractions, nodes, offsets, columns, weights, status, workspace,
                               point_extent, node_extent, extent, basis, upstream_status, gradient_spacing=None):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Grid interpolation does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Grid interpolation requires CPU, CUDA or Vulkan")
    if not all(isinstance(e, DeviceExtent) for e in (point_extent, node_extent, extent)):
        raise TypeError("Provide DeviceExtent objects for points, nodes and entries")
    if not isinstance(fractions, ScalarNdarray) or len(fractions.shape) != 2:
        raise TypeError("fractions must be a rank-2 scalar ndarray")
    if not isinstance(basis, str) or basis not in ("linear", "quadratic"):
        raise ValueError("Expected linear or quadratic basis")
    n, v, c = point_extent.capacity, node_extent.capacity, extent.capacity
    dim = int(fractions.shape[1])
    if dim not in (2, 3) or min(n, v, c) <= 0:
        raise ValueError("Expected positive capacities and 2D or 3D points")
    gradients = gradient_spacing is not None
    rows = n * (dim + 1) if gradients else n
    if 4 * max(n * (dim + 1), v * (dim + 1), rows + 1, 3 * v, c) > 0x7FFFFFFF:
        raise ValueError("Grid interpolation storage exceeds the signed 32-bit byte range")
    arrays = {}
    for name, buf, shape in (
        ("cells", cells, (n, dim + 1)), ("nodes", nodes, (v, dim + 1)),
        ("offsets", offsets, (rows + 1,)), ("columns", columns, (c,)),
        ("status", status, (1,)), ("workspace", workspace, (3 * v,)),
        ("point_state", point_extent.state, (2,)), ("node_state", node_extent.state, (2,)),
        ("state", extent.state, (2,)),
    ):
        bind_array(arrays, name, buf, ti.i32, shape)
    bind_array(arrays, "fractions", fractions, ti.f32, (n, dim))
    bind_array(arrays, "weights", weights, ti.f32, (c,))
    if gradients:
        bind_array(arrays, "gradient_spacing", gradient_spacing, ti.f32, (dim,))
    if upstream_status is not None:
        bind_array(arrays, "upstream_status", upstream_status, ti.i32, (1,))
    layout = _Layout(n, v, dim, basis, c, upstream_status is not None, gradients)
    return _dispatches(layout), arrays, layout


@lru_cache(maxsize=64)
def _dispatches(o):
    keys = ti.types.ndarray(ti.i32, 2)
    coords = ti.types.ndarray(ti.f32, 2)
    index = ti.types.ndarray(ti.i32, 1)
    values = ti.types.ndarray(ti.f32, 1)
    width = 2 if o.basis == "linear" else 3
    bucket, _ = point_directory(o.nodes)
    stride = o.dim + 1 if o.gradients else 1
    rows = o.n * stride

    @ti.func
    def axis(f, digit, differentiate):
        shift, factor, present = digit, ti.f32(1.0) - f, True
        if ti.static(width == 2):
            if digit == 1:
                factor, present = f, f != 0
            if differentiate:
                factor, present = ti.f32(-1.0) if digit == 0 else ti.f32(1.0), True
        else:
            # The center is the nearest integer, with ties going right.
            # Keep the short distance to the support boundary in local units.
            center = ti.cast(f >= ti.f32(0.5), ti.i32)
            shift = center + digit - 1
            t = f - ti.cast(center, ti.f32)
            if digit == 1:
                factor = ti.f32(0.75) - t * t
                if differentiate:
                    factor, present = -ti.f32(2.0) * t, f != 0
            else:
                r = ti.f32(0.5) - t if digit == 0 else ti.f32(0.5) + t
                factor = ti.f32(0.5) * r * r
                if differentiate:
                    factor = -r if digit == 0 else r
                present = not (digit == 2 and f == ti.f32(0.5))
        return shift, factor, present

    @ti.func
    def split(x):
        # Carry exponents separately so that a small derivative times
        # transverse weights can still be divided by a small spacing.
        bits = ti.bit_cast(x, ti.u32)
        exponent = ti.cast((bits >> 23) & ti.u32(255), ti.i32) - 127
        unit = (bits & ti.u32(0x807FFFFF)) | ti.u32(0x3F800000)
        return ti.bit_cast(unit, ti.f32), exponent

    @ti.func
    def candidate(cells: ti.template(), fractions: ti.template(), spacing: ti.template(), i, component, s):
        cell = ti.Vector.zero(ti.i32, o.dim)
        weight, present, overflow = ti.f32(1.0), True, ti.u32(0)
        exponent = 0
        for d in ti.static(range(o.dim)):
            digit = (s // (width ** d)) % width
            derivative = component == d + 1
            shift, factor, inside = axis(fractions[i, d], digit, derivative)
            present = present and inside
            if ti.static(o.gradients):
                if component != 0:
                    factor, power = split(factor)
                    exponent += power
            weight *= factor
            a = ti.bit_cast(cells[i, d + 1], ti.u32)
            b = ti.bit_cast(shift, ti.u32)
            total = a + b
            overflow |= (a ^ total) & (b ^ total)
            cell[d] = ti.bit_cast(total, ti.i32)
        code = 0
        if present:
            if ti.static(o.gradients):
                if component != 0:
                    step, power = split(spacing[component - 1])
                    unit, scale = split(weight / step)
                    exponent += scale - power
                    if exponent < -126 or exponent > 127:
                        code = 2
                    else:
                        weight = unit * ti.bit_cast(ti.cast(exponent + 127, ti.u32) << 23, ti.f32)
            if (overflow >> 31) != 0 or weight == 0 or invalid(weight):
                code = 2
        return cell, weight, present, code

    @ti.func
    def intern(nodes: ti.template(), w: ti.template(), size, group, cell):
        h = bucket(group, cell)
        j = w[h]
        while 0 <= j < size:
            same = nodes[j, 0] == group
            for d in ti.static(range(o.dim)):
                same = same and nodes[j, d + 1] == cell[d]
            if same:
                break
            j = w[2 * o.nodes + j]
        if j < 0 and size < o.nodes:
            j = size
            nodes[j, 0] = group
            for d in ti.static(range(o.dim)):
                nodes[j, d + 1] = cell[d]
            w[2 * o.nodes + j] = w[h]
            w[h] = j
        return j

    @ti.func
    def fill(cells: ti.template(), fractions: ti.template(), ps: ti.template(), prior: ti.template(),
             w: ti.template(), nodes: ti.template(), offsets: ti.template(), columns: ti.template(),
             weights: ti.template(), ns: ti.template(), es: ti.template(), status: ti.template(), spacing: ti.template()):
        # One writer owns insertion order. Bound each append independently.
        n, size, total, code = ps[0], 0, 0, 0
        if ps[1] != 0 or n < 0 or n > o.n:
            code = 4
        if ti.static(o.gradients):
            if code == 0:
                for d in ti.static(range(o.dim)):
                    step = spacing[d]
                    if invalid(step) or step <= 0:
                        code = 6
        if ti.static(o.chained):
            if prior[0] != 0:
                code = 5
        if code == 0:
            for h in range(2 * o.nodes):
                w[h] = -1
            for row in range(n * stride):
                i, component = row // stride, row % stride
                offsets[row] = total
                for d in ti.static(range(o.dim)):
                    f = fractions[i, d]
                    if invalid(f) or f < 0 or f >= 1:
                        code = 1
                if code != 0:
                    break
                # Full value rows already map every stencil slot to a node.
                # A derivative may omit slots, but cannot change their cells.
                # At sparse knots use the directory as usual, since a linear
                # right derivative can also introduce a new node.
                value_start = -1
                if ti.static(o.gradients):
                    if component != 0:
                        base = row - component
                        if offsets[base + 1] - offsets[base] == width ** o.dim:
                            value_start = offsets[base]
                for s in range(width ** o.dim):
                    cell, weight, present, bad = candidate(cells, fractions, spacing, i, component, s)
                    if bad != 0:
                        code = bad
                        break
                    if present:
                        if total >= o.capacity:
                            code = 3
                            break
                        j = -1
                        if value_start >= 0:
                            j = columns[value_start + s]
                        else:
                            j = intern(nodes, w, size, cells[i, 0], cell)
                            if j < 0:
                                code = 3
                                break
                            if j == size:
                                size += 1
                        columns[total], weights[total] = j, weight
                        total += 1
                if code != 0:
                    break
        if code != 0:
            size, total = 0, 0
        ns[0], es[0] = size, total
        ns[1], es[1] = ti.cast(code != 0, ti.i32), ti.cast(code != 0, ti.i32)
        status[0] = code

    @ti.kernel
    def build(cells: keys, fractions: coords, ps: index, prior: index, w: index, nodes: keys,
              offsets: index, columns: index, weights: values, ns: index, es: index, status: index):
        for writer in range(1):
            fill(cells, fractions, ps, prior, w, nodes, offsets, columns, weights, ns, es, status, weights)

    @ti.kernel
    def build_gradient(cells: keys, fractions: coords, ps: index, prior: index, w: index, nodes: keys,
                       offsets: index, columns: index, weights: values, ns: index, es: index, status: index,
                       spacing: values):
        for writer in range(1):
            fill(cells, fractions, ps, prior, w, nodes, offsets, columns, weights, ns, es, status, spacing)

    span = max(rows + 1, o.nodes, o.capacity)

    @ti.kernel
    def finish(ps: index, ns: index, es: index, nodes: keys, offsets: index, columns: index, weights: values):
        for i in range(span):
            if i <= rows and (es[1] != 0 or i // stride >= ps[0]):
                offsets[i] = es[0]
            if ns[0] <= i < o.nodes:
                for d in ti.static(range(o.dim + 1)):
                    nodes[i, d] = 0
            if es[0] <= i < o.capacity:
                columns[i], weights[i] = -1, ti.f32(0.0)

    prior = "upstream_status" if o.chained else "point_state"
    table = ("nodes", "offsets", "columns", "weights")
    states = ("node_state", "state")
    inputs = ("cells", "fractions", "point_state", prior, "workspace") + table + states + ("status",)
    first = (build_gradient, inputs + ("gradient_spacing",)) if o.gradients else (build, inputs)
    return (
        first,
        (finish, ("point_state",) + states + table),
    )


def device_grid_interpolation(cells, fractions, nodes, offsets, columns, weights, status, workspace, *,
                              point_extent, node_extent, extent, basis="linear", upstream_status=None,
                              gradient_spacing=None):
    """Build a shared sparse interpolation table for split 2D or 3D points.

    Use disjoint arrays. cells contains i32 (group, lower coordinates),
    fractions contains f32 local coordinates in [0, 1). Provide three i32
    workspace elements per node slot. Linear or centered quadratic B-spline
    support is visited first axis fastest. Only positive weights are stored.
    Bad fractions (1), coordinate or weight range (2), capacity (3), point
    state (4) or upstream failure (5) clear the table and flag both counts.

    Pass gradient_spacing as D positive normal f32 step sizes to emit D+1
    rows per point instead. Row zero of each block samples the value, then
    one row per axis samples the physical derivative. Store all nonzero
    coefficients in these rows, including right derivatives at linear
    knots. Invalid spacing fails the table with status 6.
    """
    dispatches, arrays, _ = prepare_grid_interpolation(
        cells, fractions, nodes, offsets, columns, weights, status, workspace,
        point_extent, node_extent, extent, basis, upstream_status, gradient_spacing,
    )
    for kernel, ports in dispatches:
        kernel(*(arrays[name] for name in ports))
