"""Choosing synthetic full-stroke fits. Policy remains outside the geometry library."""

from dataclasses import dataclass

import numpy as np
import taichi_forge as ti
from scipy.spatial import QhullError
from taichi_forge.geometry._processing.acd import Partition
from taichi_forge.geometry._core.homogeneous import _Unresolved
from taichi_forge.geometry._processing.acd_sections import SectionBuilder

from benchmarks.geometry_acd_sections import sleeve, witnesses
from benchmarks.geometry_acd_sweeps import check, lower_bound


@dataclass(frozen=True)
class Sweep:
    origin: tuple
    direction: tuple
    radius: float

    def __post_init__(self):
        if (
            len(self.origin) != 3
            or len(self.direction) != 3
            or not all(np.isfinite((*self.origin, *self.direction, self.radius)))
            or not any(self.direction)
            or self.radius <= 0
        ):
            raise ValueError("expected a finite line and positive radius")


@dataclass(frozen=True)
class Requirements:
    clear: tuple
    stops: tuple
    material: tuple = ()


def fit_case(runout=40):
    axis = (0.0, 0.0, 1.0)

    def gauge(offset, r):
        return Sweep(tuple(map(float, (np.array(offset, float) * 1.0e-6).astype(np.float32))), axis, r * 1.0e-6)

    angles = (2 * np.arange(64) + 1) * np.pi / 64
    small = tuple(gauge((4502 * np.cos(a), 4502 * np.sin(a), 0), 500) for a in angles)
    return Requirements(
        (gauge((0, 0, 0), 4950 + runout), Sweep((0.0, 0.0, 0.0), (0.015, 0.0, 1.0), 0.00495)),
        (gauge((0, 0, 0), 5050),) + small,
        tuple(map(tuple, witnesses())),
    )


def workspace(x, t, error=35.0e-6):
    return SectionBuilder(ti.geometry.SurfaceTopology(len(x), t), x, max_error=error)


def _normal(points, sweep):
    """Closest edge of the projected hull. Only proposes a separating direction."""
    from scipy.spatial import ConvexHull

    d = np.array(sweep.direction, float)
    d /= np.linalg.norm(d)
    b = np.cross(d, np.eye(3)[np.argmin(abs(d))])
    b /= np.linalg.norm(b)
    axes = np.array((b, np.cross(d, b)))
    q = (points - sweep.origin) @ axes.T
    eq = ConvexHull(q).equations
    # A convex polygon is contained in every inward support half-space.
    return -eq[eq[:, 2].argmax(), :2] @ axes


def spans(r):
    return np.vstack([p.vertices[p.triangles] for p in r.pieces])


def distances(tri, sweep, origins):
    """Independent f64 check including projected interiors and edge extrema."""
    d = np.array(sweep.direction, float)
    d /= np.linalg.norm(d)
    a = np.asarray(tri, float).reshape(-1, 3)
    h = np.roll(tri, -1, axis=1).reshape(-1, 3).astype(float) - a
    h -= np.outer(h @ d, d)
    hh = (h * h).sum(1)
    orient = np.cross(h, d)
    result = []
    for o in origins:
        p = a - o
        p -= np.outer(p @ d, d)
        turns = np.einsum("ij,ij->i", p, orient).reshape(-1, 3)
        if ((turns > 0).all(1) | (turns < 0).all(1)).any():
            result.append(0.0)
            continue
        t = np.divide(-(h * p).sum(1), hh, out=np.zeros_like(hh), where=hh > 0)
        q = p + np.clip(t, 0, 1)[:, None] * h
        result.append(np.sqrt(np.einsum("ij,ij->i", q, q).min()))
    return np.array(result)


@dataclass(frozen=True)
class Choice:
    status: str
    reason: str
    bound: int
    result: Partition | None = None
    attempts: tuple = ()


def _segment(b, seq, left, right, req, rays, target, moving, supports):
    # Reuse supports across the movement and subdivision trials. Only the
    # scalar target changes. Final validation never consumes this cache.
    if seq not in supports:
        ids = b.vertices(seq)
        ends = set(b.interface(left, seq[0])) | set(b.interface(seq[-1], right))
        x = b.positions[ids]
        try:
            rows = []
            for sweep in req.clear:
                normal = _normal(x, sweep)
                rows.append((normal, sweep.radius - (x - sweep.origin) @ normal))
        except QhullError:
            return None
        supports[seq] = (ids, ends, rows)
    ids, ends, rows = supports[seq]
    shifts = {}
    for normal, base in rows:
        need = base + target
        for i, h in zip(ids, need):
            if h > 0:
                gain = rays[i] @ normal
                if not moving or i not in ends or gain <= 0 or h > b.error * gain:
                    return None
                shifts[i] = max(shifts.get(i, 0.0), h / gain)
    return shifts


def _plan(b, req, target, moving, span, minimum, supports, equal=None):
    # Fix a deterministic start in the section graph. Each interval has
    # its own support estimate. A shared endpoint takes the larger request.
    seq = b.order
    n = len(seq)
    primary = req.clear[0]
    d = np.array(primary.direction, float)
    d /= np.linalg.norm(d)
    rays = b.positions - primary.origin
    rays -= np.outer(rays @ d, d)
    rays /= np.maximum(np.linalg.norm(rays, axis=1)[:, None], np.finfo(float).tiny)
    fixed = {}
    if equal:
        tail = 0
        for part in np.array_split(seq, min(n, equal)):
            fixed[tail] = tail + len(part)
            tail += len(part)
    # Each state is a feasible prefix under the *proposal* model only.
    # Preserve the count so a proven lower bound cannot be undercut.
    states = [{} for _ in range(n + 1)]
    states[0][0] = (0.0, (), {})
    for i in range(n):
        if not states[i]:
            continue
        for j in ([fixed[i]] if fixed else range(i + 1, min(n, i + span) + 1)):
            if n > 1 and i == 0 and j == n and b.interface(seq[-1], seq[0]):
                continue
            shifts = _segment(b, seq[i:j], seq[i - 1], seq[j % n], req, rays, target, moving, supports)
            if shifts is None:
                continue
            penalty = sum(v * v for v in shifts.values())
            for count, (cost, groups, old) in states[i].items():
                k = min(count + 1, minimum)
                rank = (len(groups) + 1, cost + penalty)
                if k in states[j]:
                    prev = states[j][k]
                    if (len(prev[1]), prev[0]) <= rank:
                        continue
                delta = old.copy()
                for v, h in shifts.items():
                    delta[v] = max(h, delta.get(v, 0.0))
                states[j][k] = (rank[1], groups + (seq[i:j],), delta)
    if minimum not in states[n]:
        return None
    _, groups, delta = states[n][minimum]
    y = b.positions.copy()
    for i, h in delta.items():
        y[i] += rays[i] * h
    return groups, y.astype(np.float32)


def _scores(tri, req):
    values = []
    for sweeps, sign in ((req.clear, 1.0), (req.stops, -1.0)):
        axes = {}
        for i, s in enumerate(sweeps):
            axes.setdefault(s.direction, []).append(i)
        result = np.empty(len(sweeps))
        for ids in axes.values():
            ds = distances(tri, sweeps[ids[0]], [sweeps[i].origin for i in ids])
            result[ids] = sign * (ds - [sweeps[i].radius for i in ids])
        values.append(result)
    return tuple(values)


def choose(b, req, limit, *, policy="combined", span=4, guard=0.0, score=_scores):
    """Select a certified full-stroke proxy. No solver or contact-policy assumptions."""
    if not req.clear or not req.stops or policy not in ("combined", "split", "move"):
        raise ValueError("expected passage and stop requirements and a valid policy")
    if type(limit) is not int or type(span) is not int or min(limit, span) < 1 or not np.isfinite(guard) or guard < 0:
        raise ValueError("invalid budget")
    floor = max(1, len(lower_bound(req)))
    if limit < floor:
        return Choice("infeasible", "incompatible swept stops", floor)
    supports = {}
    attempts = []
    best = None

    def trial(plan, label):
        nonlocal best
        if plan is None or len(plan[0]) > limit:
            attempts.append((label, "no proposal in budget"))
            return None
        r = b.pack(*plan, max_nodes=limit)
        if not r.pieces:
            attempts.append((label, r.reason))
            return None
        clear, stop = score(spans(r), req)
        v = check(r.pieces, req, guard)
        margins = (float(min(clear)), float(min(stop)))
        attempts.append((label, len(r.pieces), margins, v))
        if v.passed:
            rank = (len(r.pieces), -min(margins), max(p.error_bound for p in r.pieces))
            if best is None or rank < best[0]:
                best = (rank, r, label)
        return margins

    fine = tuple((i,) for i in b.order)
    if floor > len(fine):
        return Choice("inconclusive", "more sections needed", floor)
    span = min(span, len(fine))
    while span >= 1 and floor < len(fine):
        if policy != "split":
            # Balance the two limiting slacks once. Snapping and shape
            # changes can break this linear estimate. Always recheck.
            equal = limit if policy == "move" else None
            plan = _plan(b, req, guard, True, span, floor, supports, equal)
            m = trial(plan, "support")
            if m and m[1] > m[0] and b.error:
                tick = b.error / 256
                target = guard + round(0.5 * (m[1] - m[0]) / tick) * tick
                trial(_plan(b, req, target, True, span, floor, supports, equal), "balanced")
        if policy != "move" and (best is None or best[0][0] > floor):
            trial(_plan(b, req, guard, False, span, floor, supports), "split")
        if best or policy == "move":
            break
        # A wide interval can satisfy all support inequalities and still
        # fail the independent occupancy proof. Retry shorter intervals.
        span //= 2
    if best is None and len(fine) <= limit and (policy == "combined" or floor == len(fine)):
        trial((fine, b.positions), "unmerged")
    if best is None:
        return Choice("inconclusive", "no certified plan", floor, None, tuple(attempts))
    return Choice("accepted", best[2], floor, best[1], tuple(attempts))


def guide(flip=False, bulge=0.04):
    """A flared guide with more transverse clearance on one side."""
    x, t = sleeve(flip=flip)
    xy = x[:, :2].astype(float)
    v = xy / np.linalg.norm(xy, axis=1)[:, None]
    x[:, :2] = xy * (1 + bulge * (1 + v[:, 0]) + 0.05 * v[:, 1] ** 2)[:, None]
    # Generate stop locations as offsets along the actual polygon normals.
    # These are constraints on this fixture, never section identifiers.
    a = x[-64:, :2].astype(float)
    h = np.roll(a, -1, axis=0) - a
    inward = np.column_stack((-h[:, 1], h[:, 0])) / np.linalg.norm(h, axis=1)[:, None]
    q = a + h / 2 + inward * 0.000498
    spec = fit_case()
    small = tuple(Sweep((float(px), float(py), 0.0), (0.0, 0.0, 1.0), 0.0005) for px, py in q.astype(np.float32))
    req = Requirements(spec.clear, spec.stops[:1] + small, ())
    return x, t, req


def build_proxy(x, t, req, limit, *, error=35e-6, policy="combined", span=4, guard=0.0, score=_scores):
    """One-shot caller, including admission. Invalid shells never enter the planner."""
    try:
        b = workspace(x, t, error)
    except _Unresolved as exc:
        return Choice("inconclusive", str(exc), 0)
    except ValueError as exc:
        return Choice("rejected", str(exc), 0)
    return choose(b, req, limit, policy=policy, span=span, guard=guard, score=score)


def uniform(b, pieces, offset=0.0):
    """Control specific to the sleeve fixture. Never used for plan selection."""
    y = b.positions.copy()
    if offset:
        u = np.linalg.norm(y[:, :2], axis=1)
        mask = u < 0.008
        y[mask, :2] *= 1.0 + offset / u[mask, None]
    return b.pack(np.array_split(b.order, pieces), y.astype(np.float32), max_nodes=pieces)


def run():
    from benchmarks.geometry_acd_sections_audit import audit

    x, t = sleeve()
    b = workspace(x, t)
    spec = fit_case()
    print("source", _scores(x[t], spec)[0] * 1.0e6, "minimum stop um", min(_scores(x[t], spec)[1]) * 1.0e6)
    for count, shift in ((32, 0.0), (64, 0.0), (32, 14.2), (32, 18.16)):
        r = uniform(b, count, shift * 1.0e-6)
        verdict = check(r.pieces, spec)
        clear, stop = _scores(spans(r), spec)
        print(
            count,
            shift,
            "pass/stop um",
            clear * 1.0e6,
            min(stop) * 1.0e6,
            "blocked/missed/lost",
            len(verdict.blocked),
            len(verdict.missed),
            len(verdict.lost),
        )
    for runout, limit in ((40, 32), (48, 32), (48, 64)):
        req = fit_case(runout)
        choice = choose(b, req, limit)
        print("runout", runout, limit, choice.status, choice.reason, "bound", choice.bound)
        if choice.result:
            r = choice.result
            clear, stop = _scores(spans(r), req)
            print(
                "pieces",
                len(r.pieces),
                "bound um",
                max(p.error_bound for p in r.pieces) * 1.0e6,
                "pass/stop um",
                clear * 1.0e6,
                min(stop) * 1.0e6,
                "weakest",
                int(stop.argmin()),
            )
            audit(x, t, r.pieces)
    x, t, req = guide()
    b = workspace(x, t)
    for policy in ("split", "move", "combined"):
        choice = choose(b, req, 32 if policy == "move" else 48, policy=policy)
        print(
            "guide",
            policy,
            choice.status,
            choice.reason,
            len(choice.result.pieces) if choice.result else None,
            "cached groups",
            b.cached_groups,
        )


if __name__ == "__main__":
    run()
