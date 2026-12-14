"""Register-level fixed supports, independent of geometry and query state."""

import taichi_forge as ti


@ti.func
def _row(view: ti.template(), world, i):
    if ti.static(view is None):
        return i
    else:
        return view.row(world, i)


@ti.func
def interpolate(
    ids, weights, values: ti.template(), view: ti.template() = None, world=0
):
    """Apply a fixed scalar row to scalar or vector values. IDs are physical."""
    ti.static_assert(ids.n == weights.n)
    y = weights[0] * values[_row(view, world, ids[0])]
    for k in ti.static(range(1, ids.n)):
        y += weights[k] * values[_row(view, world, ids[k])]
    return y


@ti.func
def scatter_add(
    ids, weights, value, output: ti.template(), view: ti.template() = None, world=0
):
    """Add the transpose of interpolate. The caller owns destination clearing."""
    ti.static_assert(ids.n == weights.n)
    for k in ti.static(range(ids.n)):
        output[_row(view, world, ids[k])] += weights[k] * value
