"""Masked trilinear face sampling and its value transpose on a fixed mask.

Run with cpu, cuda or vulkan. Initialize Taichi before calling transfer.
Each invocation builds its own eight-corner rows.
"""

import sys
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti

MISSING, VALUE, ZERO = 0, 1, 2
OFFSETS = np.indices((2, 2, 2)).reshape(3, 8).T


@ti.func
def _sample(st, values: ti.template(), state: ti.template()):
    # Unlike strict sample_grid, retain partial rows. Never load the payload
    # of a missing face or a prescribed zero, even for one-sided derivatives.
    basis = ti.Vector.zero(ti.f32, 8)
    known = ti.Vector.zero(ti.i32, 8)
    data = ti.Vector.zero(ti.f32, 8)
    mass, reference, residual = 0.0, 0.0, 0.0
    gradient, slope, edge_mass = ti.math.vec3(0), ti.math.vec3(0), ti.math.vec3(0)
    if st.covered:
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            slot = ti.static(4 * i + 2 * j + k)
            idx, w = ti.geometry.grid_corner(st.base, st.fraction, st.shape, ti.math.ivec3(i, j, k))
            basis[slot] = w
            kind = state[idx]
            if kind != MISSING:
                known[slot] = 1
                if kind == VALUE:
                    data[slot] = values[idx]
                if w > 0:
                    # Subtract a contributing value before accumulating. This
                    # preserves constant fields even on a partial stencil.
                    if mass == 0:
                        reference = data[slot]
                    residual += w * (data[slot] - reference)
                    mass += w

    weights = basis * known
    if mass > 0:
        residual /= mass
        for a in ti.static(range(3)):
            # Slots are ordered XYZ with strides 4, 2, 1. The sum of the two
            # unmasked weights is the transverse factor for this edge.
            stride = ti.static(4 >> a)
            for lo in ti.static(range(8)):
                if ti.static((lo & stride) == 0):
                    hi = ti.static(lo + stride)
                    t = basis[lo] + basis[hi]
                    diff = data[hi] - data[lo]
                    if t > 0:
                        # d(N/W) = (dN - value * dW) / W for a fixed mask.
                        # A zero-weight endpoint can affect this derivative.
                        jump = known[hi] - known[lo]
                        gradient[a] += t * ((diff - reference * jump) - residual * jump)
                    if weights[lo] > 0 and weights[hi] > 0:
                        slope[a] += t * diff
                        edge_mass[a] += t
            gradient[a] /= mass * st.spacing[a]
            if edge_mass[a] > 0:
                slope[a] /= edge_mass[a] * st.spacing[a]
    return ti.Struct(
        weights=weights, mass=mass, value=reference + residual, gradient=gradient, slope=slope, edge_mass=edge_mass
    )


@ti.kernel
def _transfer(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    spacing: ti.math.vec3,
    side: ti.math.ivec3,
    state: ti.types.ndarray(ti.i32, 3),
    values: ti.types.ndarray(ti.f32, 3),
    loads: ti.types.ndarray(ti.f32, 1),
    base: ti.types.ndarray(ti.math.ivec3, 1),
    flags: ti.types.ndarray(ti.math.ivec2, 1),
    weights: ti.types.ndarray(ti.types.vector(8, ti.f32), 1),
    samples: ti.types.ndarray(ti.math.vec4, 1),
    edges: ti.types.ndarray(ti.math.vec3, 2),
    scatter: ti.types.ndarray(ti.f32, 3),
):
    for i in range(points.shape[0]):
        st = ti.geometry.grid_stencil(points[i], first, spacing, ti.math.ivec3(state.shape), side)
        r = _sample(st, values, state)
        base[i] = st.base
        flags[i] = ti.math.ivec2(st.valid, st.covered)
        weights[i] = r.weights
        samples[i] = ti.math.vec4(r.value, r.gradient)
        edges[i, 0], edges[i, 1] = r.edge_mass, r.slope
        if r.mass > 0:
            for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
                w = r.weights[4 * a + 2 * b + c]
                if w > 0:
                    ti.atomic_add(scatter[st.base + ti.math.ivec3(a, b, c)], (w / r.mass) * loads[i])


def transfer(points, first, spacing, state, values, loads, *, side=(1, 1, 1)):
    """Gather one scalar component and scatter one scalar load per query.

    Use XYZ storage. VALUE selects finite payloads. ZERO contributes a fixed
    zero to the weighted mean. MISSING removes the node. scatter is the
    transpose on variable payloads, with fixed contributions in zero_load.
    The sample hull is closed. Outside and empty rows have supported=False,
    zero outputs and NaN centers. Invalid coordinates raise ValueError.

    weights are unnormalized, ordered by OFFSETS from base. span is the
    affine dimension of their positive support. gradient is the
    coordinate derivative with fixed state. Use the right cell at interior
    knots (left for negative side components), and the inward cell at the
    last sample. slope averages parallel differences only where both ends
    have positive weight. edge_mass sums their transverse weights. Check
    edge_mass > 0 per axis before using slope.
    """
    points, first, spacing, values, loads = (
        np.ascontiguousarray(x, np.float32) for x in (points, first, spacing, values, loads)
    )
    state, side = np.asarray(state), np.asarray(side, np.int32)
    n = len(points)
    if not n or points.shape != (n, 3) or loads.shape != (n,):
        raise ValueError("expected nonempty XYZ points and one scalar load per point")
    if any(x.shape != (3,) for x in (first, spacing, side)):
        raise ValueError("expected XYZ first, spacing and side")
    if state.ndim != 3 or min(state.shape) < 2 or state.shape != values.shape:
        raise ValueError("expected matching 3D grids with at least two samples per axis")
    if not np.isin(state, (MISSING, VALUE, ZERO)).all():
        raise ValueError("invalid face state")
    state = np.ascontiguousarray(state, np.int32)
    base = np.empty((n, 3), np.int32)
    flags = np.empty((n, 2), np.int32)
    weights = np.empty((n, 8), np.float32)
    samples = np.empty((n, 4), np.float32)
    edges = np.empty((n, 2, 3), np.float32)
    scatter = np.zeros_like(values)
    _transfer(points, first, spacing, side, state, values, loads, base, flags, weights, samples, edges, scatter)
    if not flags[:, 0].all():
        raise ValueError("invalid trilinear stencil")
    if not np.isfinite(samples).all() or not np.isfinite(edges).all() or not np.isfinite(scatter).all():
        raise ValueError("nonfinite transfer")

    # Diagnostic geometry in f64, using only the actual positive-weight set.
    w = weights.astype(float)
    mass = w.sum(1)
    supported = mass > 0
    mean = (w @ OFFSETS) / np.where(supported, mass, 1)[:, None]
    center = first + (base + mean) * spacing
    center[~supported] = np.nan
    positive = weights > 0
    anchor = OFFSETS[positive.argmax(1)]
    span = np.linalg.matrix_rank((OFFSETS - anchor[:, None]) * positive[:, :, None])
    pairs = positive.reshape(n, 2, 2, 2)
    edge_count = np.stack([pairs.all(axis=a).sum((1, 2)) for a in (1, 2, 3)], axis=1)
    return SimpleNamespace(
        covered=flags[:, 1].astype(bool),
        supported=supported,
        base=base,
        weights=weights,
        mass=mass,
        center=center,
        span=span,
        value=samples[:, 0],
        gradient=samples[:, 1:],
        edge_count=edge_count,
        edge_mass=edges[:, 0],
        slope=edges[:, 1],
        scatter=np.where(state == VALUE, scatter, 0),
        zero_load=np.where(state == ZERO, scatter, 0),
    )


def face(axis):
    """One face lattice of an 8 x 8 x 8 box with a nonzero origin."""
    origin = np.array([-1.25, 0.5, -2], "f")
    h = np.array([0.25, 0.5, 1], "f")
    normal = np.eye(3, dtype=np.int32)[axis]
    first = origin + 0.5 * h * (1 - normal.astype("f"))
    ijk = np.moveaxis(np.indices(8 + normal), 0, -1)
    return first, h, ijk, origin + 3.25 * h


def run():
    print("face case W span edges center coordinate-gradient paired-slope")
    for axis in range(3):
        first, h, ijk, point = face(axis)
        xyz = first + ijk * h
        field = 1 + xyz @ [2, -1, 3]
        base = np.floor((point - first) / h).astype(int)
        full = np.ones(field.shape, np.int32)
        for name, state in (
            ("full", full),
            ("missing", (ijk != base + 1).any(-1)),
            ("layer", ijk[..., axis] == base[axis]),
            ("alternating", (ijk - base).sum(-1) % 2 == 0),
            ("zero", np.where((ijk == base).all(-1), ZERO, VALUE)),
            ("empty", 0 * full),
        ):
            data = np.where(state == VALUE, field, np.nan)
            r = transfer([point], first, h, state, data, [1.5])
            np.testing.assert_allclose(1.5 * r.value[0], np.vdot(field, r.scatter), atol=3e-6)
            print("xyz"[axis], name, r.mass[0], r.span[0], r.edge_count[0], r.center[0], r.gradient[0], r.slope[0])


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    run()
