"""Experimental linear sphere sweeps. Fixed forward placement, normalized time."""

from dataclasses import dataclass

import numpy as np

import taichi_forge as ti

from .._core.host import _budget
from .._core.storage import _bounded_f32
from .._queries.triangle import _project64
from .common import _D3, _I3, _feasible

UNKNOWN, CLEAR, CONTACT, INITIAL = -1, 0, 1, 2


@ti.func
def _clip(p, v, lo, hi, r, pad):
    # In each nearly constant coordinate test a padded enclosing interval
    # instead of dividing by an uncertain difference.
    first, last = ti.cast(0.0, ti.f64), ti.cast(1.0, ti.f64)
    for k in ti.static(range(3)):
        a, b = lo[k] - p[k] - r - pad, hi[k] - p[k] + r + pad
        if ti.abs(v[k]) <= pad:
            if a > pad or b < -pad:
                first = 2.0
        else:
            x, y = a / v[k], b / v[k]
            first, last = ti.max(first, ti.min(x, y)), ti.min(last, ti.max(x, y))
    return first, last


@ti.func
def _minimum(p, v, a, b, c, left, right):
    # Proposals only. Test both endpoints, a plane crossing, and stationary
    # distances to the three vertices and three finite supporting lines.
    features = 1
    when = left
    w0, g0, best = _project64(p + left * v, a, b, c)
    w1, g1, end = _project64(p + right * v, a, b, c)
    if end < best:
        when, best = right, end
    e, f = b - a, c - a
    n = e.cross(f)
    if n.dot(v) != 0.0 and n.dot(n) > 0.0:
        time = (a - p).dot(n) / n.dot(v)
        if left <= time <= right:
            q = (p - a) + time * v
            s, t = q.cross(f).dot(n), e.cross(q).dot(n)
            if s >= 0.0 and t >= 0.0 and s + t <= n.dot(n):
                when, best = time, 0.0
    if v.dot(v) > 0.0 and best > 0.0:
        features += 6
        vertices = ti.Matrix.rows([a, b, c])
        for j in range(3):
            x, y = vertices[j, :], vertices[(j + 1) % 3, :]
            d, h = p - x, y - x
            time = ti.min(right, ti.max(left, -d.dot(v) / v.dot(v)))
            dist = (d + time * v).norm_sqr()
            if dist < best:
                when, best = time, dist
            axis = v.cross(h)
            den = axis.dot(axis)
            if den > 0.0 and h.dot(h) > 0.0:
                time = -d.cross(h).dot(axis) / den
                if left <= time <= right:
                    z = d + time * v
                    u = z.dot(h) / h.dot(h)
                    if 0.0 <= u <= 1.0:
                        dist = (z - u * h).norm_sqr()
                        if dist < best:
                            when, best = time, dist
    return when, features


@ti.func
def _sample(p, v, a, b, c, time):
    q = p + time * v
    w, g, d2 = _project64(q, a, b, c)
    w = _feasible(w)
    y = w[0] * a + w[1] * b + w[2] * c
    u = q - y
    support = ti.max(0.0, u.dot(a - y), u.dot(b - y), u.dot(c - y))
    return u.dot(u) - 2.0 * support, u.dot(u), u.dot(v), w


@ti.func
def _leaf(p, v, a, b, c, left, right, r2, guard, steps):
    # For any time s and any x on the triangle, expand |p+s*v-x|^2
    # at feasible y. Dropping the square leaves a global affine minorant.
    upper, features = _minimum(p, v, a, b, c, left, right)
    low, high, dot, w = _sample(p, v, a, b, c, upper)
    lower = left
    state = -1
    attempts = 0
    if low + 2.0 * ti.min(dot * (left - upper), dot * (right - upper)) > r2 + guard:
        state = 0
    elif high < r2 - guard:
        # A convex squared-distance sublevel is a single time interval.
        # Once an inside point is known any earlier separated point
        # excludes the entire preceding prefix, not just a sample.
        while upper - lower > 2.0**-22 and attempts < steps:
            mid = lower + (upper - lower) * 0.5
            l, h, s, bary = _sample(p, v, a, b, c, mid)
            attempts += 1
            if h < r2 - guard:
                upper, w = mid, bary
            elif l > r2 + guard:
                lower = mid
            else:
                # Keep the band unresolved unless neighboring probes prove
                # a bracket. Trying the same midpoint cannot make progress.
                delta = (upper - lower) * 0.25
                l0, h0, s0, w0 = _sample(p, v, a, b, c, mid - delta)
                l1, h1, s1, w1 = _sample(p, v, a, b, c, mid + delta)
                if l0 > r2 + guard and h1 < r2 - guard:
                    lower, upper, w = mid - delta, mid + delta, w1
                else:
                    break
        if upper - lower <= 2.0**-22:
            state = 1
    return state, lower, upper, w, attempts, features


@ti.kernel
def _batch(
    x: ti.types.ndarray(_D3, 1),
    t: ti.types.ndarray(_I3, 1),
    leaves: ti.types.ndarray(ti.i32, 1),
    boxes: ti.types.ndarray(_D3, 2),
    origin: _D3,
    extent: ti.f64,
    rows: ti.types.ndarray(ti.f32, 2),
    out: ti.types.ndarray(ti.f64, 2),
    steps: ti.i32,
):
    for i in range(rows.shape[0]):
        p = ti.Vector([ti.cast(rows[i, k], ti.f64) for k in ti.static(range(3))]) - origin
        end = ti.Vector([ti.cast(rows[i, 3 + k], ti.f64) for k in ti.static(range(3))]) - origin
        v = end - p
        r = ti.cast(rows[i, 6], ti.f64) + ti.cast(rows[i, 7], ti.f64)
        m = ti.max(extent, ti.abs(p).max(), ti.abs(end).max(), r)
        pad = (2.0**-40) * m
        guard = pad * m
        n = leaves.shape[0]
        features = 0
        node, mask, face, nodes, tests, work = 1, 0, -1, 0, 0, 0
        low, high, runner, pending = (
            ti.cast(2.0, ti.f64),
            ti.cast(2.0, ti.f64),
            ti.cast(2.0, ti.f64),
            ti.cast(2.0, ti.f64),
        )
        weights = ti.Vector.zero(ti.f64, 3)
        while node > 0:
            nodes += 1
            left, right = _clip(p, v, boxes[node, 0], boxes[node, 1], r, pad)
            descend = False
            if left <= right and left <= high:
                if node < n:
                    a, b = node * 2, node * 2 + 1
                    la, ha = _clip(p, v, boxes[a, 0], boxes[a, 1], r, pad)
                    lb, hb = _clip(p, v, boxes[b, 0], boxes[b, 1], r, pad)
                    node = ti.select(la <= ha and (lb > hb or la <= lb), a, b)
                    mask = 2 * mask + 1
                    descend = True
                else:
                    tests += 1
                    j = leaves[node - n]
                    ids = t[j]
                    status, l, h, w, k, count = _leaf(
                        p, v, x[ids.x], x[ids.y], x[ids.z], left, right, r * r, guard, steps
                    )
                    work += k
                    features += count
                    if status < 0:
                        pending = ti.min(pending, l)
                    elif status == 1:
                        if h < high or (h == high and j < face):
                            runner = low
                            high, face, weights = h, j, w
                        else:
                            runner = ti.min(runner, l)
                        low = ti.min(low, l)
            if not descend:
                while node > 1 and (mask & 1) == 0:
                    node = node >> 1
                    mask = mask >> 1
                if node == 1:
                    node = 0
                else:
                    node = node ^ 1
                    mask -= 1
        state = 1
        if pending <= 1.0 and pending <= high:
            state, face, low, high = -1, -1, ti.min(pending, low), 1.0
        elif face < 0:
            state, low, high = 0, 1.0, 1.0
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = state, low, high, face
        out[i, 4] = ti.cast(state == 1 and runner <= high, ti.i32)
        for k in ti.static(range(3)):
            out[i, 5 + k] = weights[k]
        out[i, 12] = features
        out[i, 8], out[i, 9], out[i, 10], out[i, 11] = 0, nodes, tests, work


@dataclass(frozen=True)
class Sweep:
    state: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    safe: np.ndarray
    safe32: np.ndarray
    face: np.ndarray
    ambiguous: np.ndarray
    weights: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    normal_valid: np.ndarray
    touching_at_start: np.ndarray
    refined: np.ndarray
    initial_nodes: np.ndarray
    nodes: np.ndarray
    leaves: np.ndarray
    iterations: np.ndarray
    features: np.ndarray
    instance: object

    def interpolate(self, corners):
        """Source corner values on the representative face. Missing hits give NaNs."""
        values = self.instance.interpolate(self, corners)
        values[self.face < 0] = np.nan
        return values


def sweep(instance, rows, *, steps=26, exact_budget=0, end_pose=None):
    """Rows are stored f32 (start XYZ, end XYZ, radius, margin).

    The center follows the stored endpoints over [0,1] against a fixed
    placement. Use relative endpoints for a uniformly translating target.
    A different end placement is unsupported. No rigid-body response.
    """
    if end_pose is not None and not np.array_equal(end_pose, instance.pose):
        raise NotImplementedError("supply relative endpoints against one fixed placement")
    q = _bounded_f32(rows)
    if q.ndim != 2 or q.shape[1] != 8 or not 0 < len(q) < 2**27 or np.any(q[:, 6:] < 0):
        raise ValueError("expected nonempty (n,8) and nonnegative radius and margin")
    steps, exact_budget = _budget(steps), _budget(exact_budget)
    if steps > 64:
        raise ValueError("at most 64 bisections")
    initial_rows = np.ascontiguousarray(q[:, [0, 1, 2, 6, 7]])
    start = instance.classify(initial_rows)
    out = np.zeros((len(q), 13))
    out[:, 0], out[:, 3] = UNKNOWN, -1
    out[:, 2] = 1.0
    inside = np.flatnonzero(start.state == 1)
    if len(inside):
        hit = instance.nearest(initial_rows[inside])
        out[inside, 0], out[inside, 2], out[inside, 3] = INITIAL, 0.0, hit.face
        out[inside, 4], out[inside, 5:8] = hit.ambiguous, hit.weights
        start.nodes[inside] += hit.nodes
    stationary = (start.state == CLEAR) & np.all(q[:, :3] == q[:, 3:6], axis=1)
    out[stationary, 0], out[stationary, 1] = CLEAR, 1.0
    active = np.flatnonzero((start.state == CLEAR) & ~stationary)
    if len(active):
        batch = np.empty((len(active), 13))
        # ||R*x||_inf <= ||R||_inf * ||x||_inf. The asset bound is
        # >= 8*max|x|. Leave a factor of two for the three-term sums.
        row_sum = abs(instance.pose[:, :3].astype(float)).sum(1).max()
        extent = max(2.0**-40, min(instance._extent, instance._extent * 0.25 * row_sum))
        _batch(
            instance._vertices,
            instance.asset._faces,
            instance.asset._leaf,
            instance._boxes,
            instance.pose[:, 3].astype(float),
            extent,
            q[active],
            batch,
            steps,
        )
        out[active] = batch
    ids = np.flatnonzero(out[:, 0] == UNKNOWN)[:exact_budget]
    refined = np.zeros(len(q), bool)
    if len(ids):
        from .sweep_exact import resolve

        resolve(instance, q, ids, start.state, out)
        refined[ids] = True

    state, face = out[:, 0].astype(np.int32), out[:, 3].astype(np.int32)
    available = face >= 0
    weights = out[:, 5:8]
    weights[~available] = 0.0
    point = np.full((len(q), 3), np.nan)
    triangles = instance._world[instance.asset.t[face[available]]]
    local = np.einsum("ij,ijk->ik", weights[available], triangles)
    shift = instance.pose[:, 3]
    point[available] = local + shift
    time = out[:, 2, None]
    vec = (q[:, :3].astype(float) - shift) * (1.0 - time) + (q[:, 3:6].astype(float) - shift) * time
    vec[available] -= local
    length = np.linalg.norm(vec, axis=1)
    ambiguous = out[:, 4].astype(bool)
    valid = (state == CONTACT) & ~ambiguous & (length > 0.0) & ((q[:, 6] > 0.0) | (q[:, 7] > 0.0))
    normal = np.zeros_like(point)
    normal[valid] = vec[valid] / length[valid, None]
    safe = np.nextafter(out[:, 1], 0.0)
    safe[state == CLEAR] = 1.0
    safe32 = safe.astype("f")
    over = safe32.astype(float) > safe
    safe32[over] = np.nextafter(safe32[over], np.float32(0))
    return Sweep(
        state,
        out[:, 1],
        out[:, 2],
        safe,
        safe32,
        face,
        ambiguous,
        weights,
        point,
        normal,
        valid,
        out[:, 8].astype(bool),
        refined,
        start.nodes,
        *(out[:, i].astype(np.int32) for i in (9, 10, 11, 12)),
        instance,
    )
