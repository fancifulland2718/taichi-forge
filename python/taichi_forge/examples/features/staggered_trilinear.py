"""Masked trilinear face sampling and its value transpose on a fixed mask.

Run with cpu, cuda or vulkan. Initialize Taichi before calling transfer.
Append --walls for physical bounds, --moments for centered transfers or
--local for query-specific corner masks.
"""

import sys
from types import SimpleNamespace

import numpy as np
import taichi_forge as ti

MISSING, VALUE, ZERO = 0, 1, 2
OFFSETS = np.indices((2, 2, 2)).reshape(3, 8).T


@ti.func
def _locate(p, first, h, shape, side, lower, upper, closed, physical: ti.template()):
    st = ti.geometry.grid_stencil(p, first, h, shape, side)
    admitted = st.covered
    overlap = st.valid
    if ti.static(physical):
        admitted = st.valid
        for a in ti.static(range(3)):
            x = p[a]
            above = x > lower[a] or (closed[0] != 0 and x == lower[a])
            below = x < upper[a] or (closed[1] != 0 and x == upper[a])
            admitted = admitted and above and below

            # Keep the sample hull's coverage flag and all interior knot
            # decisions. Restore the signed cell in the outer strip from
            # the original point, including the wall-facing side of a knot.
            lo = first[a]
            hi = lo + ti.max(0.0, ti.cast(shape[a] - 1, ti.f32) * h[a])
            if x < lo or (x == lo and lower[a] < lo and side[a] < 0):
                st.base[a] = -1
                st.fraction[a] = 1.0 - (lo - x) / h[a]
                overlap = overlap and st.fraction[a] > 0
            elif x > hi or (x == hi and upper[a] > hi and side[a] >= 0):
                st.base[a] = shape[a] - 1
                st.fraction[a] = (x - hi) / h[a]
                overlap = overlap and st.fraction[a] < 1
    return st, admitted, overlap


@ti.func
def _face_moments(first, h, base, weights, mass, data, reference, residual):
    # On each axis there are only two possible positions. Center each
    # using the mass on the opposite layer. This gives exactly zero for
    # a lone layer without subtracting nearly equal world coordinates.
    lower, upper = ti.math.vec3(0), ti.math.vec3(0)
    second = ti.Matrix.zero(ti.f32, 3, 3)
    cross = ti.math.vec3(0)
    if mass > 0:
        for a in ti.static(range(3)):
            low, high = 0.0, 0.0
            for slot in ti.static(range(8)):
                if ti.static(slot & (4 >> a)):
                    high += weights[slot]
                else:
                    low += weights[slot]
            if low > 0 and high > 0:
                x0 = first[a] + ti.max(0.0, ti.cast(base[a], ti.f32) * h[a])
                x1 = first[a] + ti.max(0.0, ti.cast(base[a] + 1, ti.f32) * h[a])
                lower[a] = -(high / mass) * (x1 - x0)
                upper[a] = (low / mass) * (x1 - x0)
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            slot = ti.static(4 * i + 2 * j + k)
            if weights[slot] > 0:
                alpha = weights[slot] / mass
                d = ti.select(ti.math.ivec3(i, j, k) == 0, lower, upper)
                second += alpha * d.outer_product(d)
                # Preserve small changes about a large common field offset.
                cross += alpha * d * ((data[slot] - reference) - residual)
    return ti.Struct(first=cross, second=second, lower=lower, upper=upper)


@ti.func
def sample_face(
    p,
    first,
    h,
    side,
    lower,
    upper,
    closed,
    state: ti.template(),
    values: ti.template(),
    physical: ti.template() = True,
    moments: ti.template() = False,
    allow_corners: ti.template() = None,
    query=0,
):
    """Build one device row from matching XYZ grids and ordered bounds.

    closed is an ivec2 of lower/upper inclusion flags for queries. The
    state grid determines sample eligibility, including boundary faces.
    Check supported before using value, offset and gradient. Use positive
    edge_mass to select slope components. Scatter before changing inputs.
    With moments=True, row.moments.second is the normalized central
    position moment and row.moments.first is the centered position-value
    moment. Empty rows return zeros for both.

    Optional device function allow_corners(query, base) returns an integer
    mask for this query and the actual signed base. Bit 4*i + 2*j + k
    admits offset (i, j, k) in OFFSETS order, subject to bounds and state.
    Include zero-weight neighbors needed for one-sided derivatives.
    Derivatives hold the selected mask fixed.
    """
    shape = ti.math.ivec3(state.shape)
    st, admitted, overlap = _locate(p, first, h, shape, side, lower, upper, closed, physical)
    # Unlike strict sample_grid, retain partial rows. Never load the payload
    # of a missing face or a prescribed zero, even for one-sided derivatives.
    basis = ti.Vector.zero(ti.f32, 8)
    known = ti.Vector.zero(ti.i32, 8)
    data = ti.Vector.zero(ti.f32, 8)
    mass, reference, residual = 0.0, 0.0, 0.0
    gradient, slope, edge_mass = ti.math.vec3(0), ti.math.vec3(0), ti.math.vec3(0)
    offset = ti.math.vec3(0)
    edge_count = ti.math.ivec3(0)
    fixed = 0
    if admitted and overlap:
        allowed = allow_corners(query, st.base) if ti.static(allow_corners is not None) else 0xFF
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            slot = ti.static(4 * i + 2 * j + k)
            # Use grid_corner only for the unit cube. Its storage index
            # clamps at the last node, which would duplicate a wall face.
            corner, w = ti.geometry.grid_corner(ti.math.ivec3(0), st.fraction, ti.math.ivec3(2), ti.math.ivec3(i, j, k))
            idx = st.base + corner
            basis[slot] = w
            kind = MISSING
            if (allowed & (1 << slot)) != 0 and idx.min() >= 0 and (idx < shape).all():
                kind = state[idx]
            if kind != MISSING:
                known[slot] = 1
                if kind == VALUE:
                    data[slot] = values[idx]
                else:
                    fixed |= 1 << slot
                if w > 0:
                    # Subtract a contributing value before accumulating. This
                    # preserves constant fields even on a partial stencil.
                    if mass == 0:
                        reference = data[slot]
                    residual += w * (data[slot] - reference)
                    position = first + ti.max(0.0, ti.cast(idx, ti.f32) * h)
                    offset += w * (position - p)
                    mass += w

    weights = basis * known
    if mass > 0:
        residual /= mass
        offset /= mass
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
                        edge_count[a] += 1
            # In a truncated direction all surviving weights share one
            # factor. It cancels exactly in the normalized value.
            if st.base[a] < 0 or st.base[a] + 1 >= shape[a]:
                gradient[a] = 0.0
            else:
                gradient[a] /= mass * st.spacing[a]
            if edge_mass[a] > 0:
                slope[a] /= edge_mass[a] * st.spacing[a]
    stats = _face_moments(first, h, st.base, weights, mass, data, reference, residual) if ti.static(moments) else 0
    return ti.Struct(
        moments=stats,
        valid=st.valid,
        covered=st.covered,
        in_domain=admitted,
        supported=mass > 0,
        base=st.base,
        fixed=fixed,
        weights=weights,
        mass=mass,
        offset=offset,
        value=reference + residual,
        gradient=gradient,
        slope=slope,
        edge_mass=edge_mass,
        edge_count=edge_count,
    )


@ti.func
def scatter_face(row, load, scatter: ti.template(), zero_load: ti.template(), moment_load: ti.template() = None):
    """Accumulate the value transpose and optionally the first-moment transpose.

    Pass a vec3 moment_load only for rows built with moments=True.
    """
    if row.supported:
        for a, b, c in ti.static(ti.ndrange(2, 2, 2)):
            slot = ti.static(4 * a + 2 * b + c)
            w = row.weights[slot]
            # Only in-bounds, enabled corners were assigned positive weight.
            if w > 0:
                corner = ti.math.ivec3(a, b, c)
                idx = row.base + corner
                amplitude = ti.f32(load)
                if ti.static(moment_load is not None):
                    d = ti.select(corner == 0, row.moments.lower, row.moments.upper)
                    amplitude += moment_load.dot(d)
                contribution = (w / row.mass) * amplitude
                if (row.fixed & (1 << slot)) != 0:
                    ti.atomic_add(zero_load[idx], contribution)
                else:
                    ti.atomic_add(scatter[idx], contribution)


@ti.kernel
def _transfer(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    spacing: ti.math.vec3,
    side: ti.math.ivec3,
    lower: ti.math.vec3,
    upper: ti.math.vec3,
    closed: ti.math.ivec2,
    physical: ti.template(),
    diagnostics: ti.template(),
    state: ti.types.ndarray(ti.i32, 3),
    values: ti.types.ndarray(ti.f32, 3),
    loads: ti.types.ndarray(ti.f32),
    base: ti.types.ndarray(ti.math.ivec3, 1),
    flags: ti.types.ndarray(ti.math.ivec3, 2),
    moments: ti.types.ndarray(ti.math.vec4, 1),
    weights: ti.types.ndarray(ti.types.vector(8, ti.f32), 1),
    samples: ti.types.ndarray(ti.math.vec4, 1),
    vectors: ti.types.ndarray(ti.math.vec3, 2),
    scatter: ti.types.ndarray(ti.f32, 3),
    zero_load: ti.types.ndarray(ti.f32, 3),
):
    # Scalar loads keep their 1D layout. Only the joint path packs (a, b)
    # into four columns and writes four more vectors per query.
    with_moments = ti.static(len(loads.shape) == 2)
    for i in range(points.shape[0]):
        r = sample_face(points[i], first, spacing, side, lower, upper, closed, state, values, physical, with_moments)
        if ti.static(diagnostics):
            base[i] = r.base
            weights[i] = r.weights
        flags[i, 0] = ti.math.ivec3(r.valid, r.covered, r.in_domain)
        flags[i, 1] = r.edge_count
        moments[i] = ti.math.vec4(r.mass, r.offset)
        samples[i] = ti.math.vec4(r.value, r.gradient)
        vectors[i, 0], vectors[i, 1] = r.edge_mass, r.slope
        if ti.static(with_moments):
            vectors[i, 2] = r.moments.first
            for a in ti.static(range(3)):
                vectors[i, 3 + a] = r.moments.second[a, :]
            b = ti.math.vec3(loads[i, 1], loads[i, 2], loads[i, 3])
            scatter_face(r, loads[i, 0], scatter, zero_load, b)
        else:
            scatter_face(r, loads[i], scatter, zero_load)


def transfer(
    points,
    first,
    spacing,
    state,
    values,
    loads,
    *,
    side=(1, 1, 1),
    domain=None,
    closed=None,
    diagnostics=None,
    moment_loads=None,
):
    """Gather one scalar component and scatter one scalar load per query.

    Use XYZ storage. VALUE selects finite payloads. ZERO contributes a fixed
    zero to the weighted mean. MISSING removes the node. scatter is the
    transpose on variable payloads, with fixed contributions in zero_load.
    By default admit only the closed sample hull. For truncated rows pass
    domain=(lower_xyz, upper_xyz) and closed=(include_lower, include_upper)
    for the physical box. The two endpoint choices apply on all axes
    to query positions. Stored faces are controlled by state.
    covered always describes the sample hull. in_domain reports physical
    admission (None without a domain). supported requires admission and
    positive mass. Rejected or empty rows have zero outputs and NaN center
    and offset. Invalid coordinates raise ValueError.

    offset is the weighted center minus the original point. diagnostics
    adds base, raw weights in OFFSETS order and their affine span. It
    defaults to off with a domain and on for the original strict path.
    gradient holds the fixed-state coordinate derivative. At a knot use
    the right cell (left for negative side components), or the inward
    cell at an outer boundary. A sample hull endpoint strictly inside the
    domain has both sides. slope averages differences only where both ends
    have positive weight. edge_mass sums their transverse weights. Check
    edge_mass > 0 per axis before using slope.

    Supply (N, 3) moment_loads to request first_moment and second_moment
    and add the first-moment transpose. Pass zero vectors for the original
    scalar scatter. For normalized weights alpha and world displacements
    d from the weighted center, each corner receives alpha * (a + b.dot(d))
    for scalar load a and vector load b. The derivative is unchanged.
    """
    points, first, spacing, values, loads = (
        np.ascontiguousarray(x, np.float32) for x in (points, first, spacing, values, loads)
    )
    state, side = np.asarray(state), np.asarray(side, np.int32)
    n = len(points)
    if not n or points.shape != (n, 3) or loads.shape != (n,):
        raise ValueError("expected nonempty XYZ points and one scalar load per point")
    if moment_loads is not None:
        moment_loads = np.ascontiguousarray(moment_loads, np.float32)
        if moment_loads.shape != (n, 3):
            raise ValueError("expected one XYZ first-moment load per point")
        loads = np.column_stack((loads, moment_loads))
    if any(x.shape != (3,) for x in (first, spacing, side)):
        raise ValueError("expected XYZ first, spacing and side")
    if state.ndim != 3 or min(state.shape) < 2 or state.shape != values.shape:
        raise ValueError("expected matching 3D grids with at least two samples per axis")
    if not np.isin(state, (MISSING, VALUE, ZERO)).all():
        raise ValueError("invalid face state")
    state = np.ascontiguousarray(state, np.int32)
    physical = domain is not None
    if physical:
        bounds = np.asarray(domain, np.float32)
        closed = np.asarray(closed)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not (bounds[0] < bounds[1]).all():
            raise ValueError("expected finite ordered XYZ bounds")
        if closed.shape != (2,) or closed.dtype != np.bool_:
            raise ValueError("supply closed=(include_lower, include_upper) as booleans")
        lower, upper = bounds
    else:
        if closed is not None:
            raise ValueError("closed requires a domain")
        lower, upper, closed = first, first, (True, True)
    if diagnostics is None:
        diagnostics = not physical
    rows = n if diagnostics else 1
    base = np.empty((rows, 3), np.int32)
    weights = np.empty((rows, 8), np.float32)
    flags = np.empty((n, 2, 3), np.int32)
    moments = np.empty((n, 4), np.float32)
    samples = np.empty((n, 4), np.float32)
    vectors = np.empty((n, 2 if moment_loads is None else 6, 3), np.float32)
    scatter = np.zeros_like(values)
    zero_load = np.zeros_like(values)
    _transfer(
        points,
        first,
        spacing,
        side,
        lower,
        upper,
        np.asarray(closed, np.int32),
        physical,
        diagnostics,
        state,
        values,
        loads,
        base,
        flags,
        moments,
        weights,
        samples,
        vectors,
        scatter,
        zero_load,
    )
    if not flags[:, 0, 0].all():
        raise ValueError("invalid trilinear stencil")
    if not all(np.isfinite(x).all() for x in (moments, samples, vectors, scatter, zero_load)):
        raise ValueError("nonfinite transfer")

    mass, offset = moments[:, 0], moments[:, 1:]
    supported = mass > 0
    offset[~supported] = np.nan
    center = points.astype(float) + offset
    span = None
    if diagnostics:
        positive = weights > 0
        anchor = OFFSETS[positive.argmax(1)]
        span = np.linalg.matrix_rank((OFFSETS - anchor[:, None]) * positive[:, :, None])
        if not physical:
            # Preserve the original host diagnostics for strict callers.
            w = weights.astype(float)
            mass = w.sum(1)
            mean = (w @ OFFSETS) / np.where(supported, mass, 1)[:, None]
            center = first + (base + mean) * spacing
            center[~supported] = np.nan
    return SimpleNamespace(
        covered=flags[:, 0, 1].astype(bool),
        in_domain=flags[:, 0, 2].astype(bool) if physical else None,
        supported=supported,
        base=base if diagnostics else None,
        weights=weights if diagnostics else None,
        mass=mass,
        center=center,
        offset=offset,
        span=span,
        value=samples[:, 0],
        gradient=samples[:, 1:],
        edge_count=flags[:, 1],
        edge_mass=vectors[:, 0],
        slope=vectors[:, 1],
        first_moment=vectors[:, 2] if moment_loads is not None else None,
        second_moment=vectors[:, 3:] if moment_loads is not None else None,
        scatter=scatter,
        zero_load=zero_load,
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


def run_walls():
    """Move a query through a tangential half-cell at each wall."""
    for a in range(3):
        first, h, ijk, p = face(a)
        lower = p - 3.25 * h
        upper = lower + 8 * h
        t = (a + 1) % 3
        q = np.tile(p, (5, 1))
        q[:, t] = lower[t] + h[t] * np.array([-0.2, 0.2, 0.5, 7.8, 8.0])
        field = 1 + (first + ijk * h) @ [2, -1, 3]
        state = np.full(field.shape, VALUE, np.int32)
        loads = np.array([2, -1, 3, 1, 2], "f")
        r = transfer(q, first, h, state, field, loads, domain=(lower, upper), closed=(True, False))
        np.testing.assert_allclose(r.mass, [0, 0.7, 1, 0.7, 0], atol=1e-6)
        np.testing.assert_allclose(r.offset[[1, 3], t] / h[t], [0.3, -0.3], atol=1e-6)
        np.testing.assert_allclose(np.vdot(r.value, loads), np.vdot(field, r.scatter), atol=4e-6)
        print("xyz"[a], "in domain", r.in_domain, "covered", r.covered, "supported", r.supported)
        print("W", r.mass, "offset/h", r.offset[:, t] / h[t], "pairs", r.edge_count[:, t])


def run_moments():
    """Remove the high corner of a unit cell and pair both outputs."""
    xyz = OFFSETS.reshape(2, 2, 2, 3)
    slope = np.array([2, -1, 3])
    field = 1 + xyz @ slope
    state = np.full(field.shape, VALUE, np.int32)
    state[1, 1, 1] = MISSING
    a, b = 1.5, np.array([1, -2, 0.25])
    r = transfer([[0.5] * 3], [0] * 3, [1] * 3, state, field, [a], moment_loads=[b])
    expected = (14 * np.eye(3) - 2) / 49
    np.testing.assert_allclose(r.mass, 7 / 8)
    np.testing.assert_allclose(r.offset, -1 / 14, atol=1e-7)
    np.testing.assert_allclose(r.second_moment[0], expected, atol=1e-7)
    np.testing.assert_allclose(r.first_moment[0], expected @ slope, atol=2e-7)
    work = a * r.value[0] + b @ r.first_moment[0]
    np.testing.assert_allclose(work, np.vdot(field, r.scatter), atol=5e-7)
    print("W", r.mass[0], "center offset", r.offset[0])
    print("second moment", r.second_moment[0], "first moment", r.first_moment[0], sep="\n")
    print("joint pairing error", work - np.vdot(field, r.scatter))


def run_local():
    """Two overlapping rows on one face grid, each with its own allowed layers."""
    shape = (9, 8, 8)
    state = ti.field(ti.i32, shape=shape)
    values = ti.field(ti.f32, shape=shape)
    scatter = ti.field(ti.f32, shape=shape)
    zero_load = ti.field(ti.f32, shape=shape)
    last_x = ti.field(ti.i32, shape=2)
    points = ti.field(ti.math.vec3, shape=2)
    results = ti.field(ti.math.vec3, shape=2)

    @ti.func
    def allowed(query, base):
        # Each X layer spans four consecutive slots. The caller chooses
        # the largest reachable X index separately for each query.
        end = last_x[query]
        return ti.select(end < base.x, 0, ti.select(end == base.x, 0x0F, 0xFF))

    @ti.kernel
    def apply():
        for i in points:
            row = sample_face(
                points[i],
                ti.math.vec3(0, 0.25, 0.5),
                ti.math.vec3(0.25, 0.5, 1),
                ti.math.ivec3(1),
                ti.math.vec3(0),
                ti.math.vec3(2, 4, 8),
                ti.math.ivec2(1, 0),
                state,
                values,
                allow_corners=allowed,
                query=i,
            )
            results[i] = ti.math.vec3(row.base.x, row.mass, row.value)
            scatter_face(row, 1.0 + i, scatter, zero_load)

    state.fill(VALUE)
    values.from_numpy(np.where(np.indices(shape)[0] < 4, 4, 100).astype("f"))
    points[0], points[1] = [0.8125, 2, 4], [0.9375, 2, 4]
    last_x[0], last_x[1] = 3, 4
    apply()
    np.testing.assert_array_equal(results.to_numpy(), [[3, 0.75, 4], [3, 1, 76]])
    np.testing.assert_array_equal(scatter.to_numpy().sum((1, 2))[3:5], [1.5, 1.5])
    print("base x, W, mean", results.to_numpy())
    last_x[0] = 4
    points[1] = [1.0625, 2, 4]
    scatter.fill(0)
    apply()
    np.testing.assert_array_equal(results.to_numpy(), [[3, 1, 28], [4, 0.75, 100]])
    print("updated", results.to_numpy())


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    if "--local" in sys.argv[2:]:
        run_local()
    elif "--moments" in sys.argv[2:]:
        run_moments()
    elif "--walls" in sys.argv[2:]:
        run_walls()
    else:
        run()
