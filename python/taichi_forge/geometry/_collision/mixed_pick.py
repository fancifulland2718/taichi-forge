"""Internal pointer picks. Exact order for one grid and a small instance world."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product

import numpy as np

from .._core.host import _budget
from .._core.polynomial import _partition, _restrict, _roots, _side, _sign, _value
from .._queries.grid_rays import (
    ENDPOINT,
    ENTER,
    EXHAUSTED,
    EXIT,
    INVALID,
    LEVEL,
    MISS,
    TOUCH,
    UNCERTAIN,
)
from .layers import HIT, Rays, _exact

TRIANGLE = 6
_CORNERS = tuple(product(range(2), repeat=3))


@dataclass(frozen=True)
class Candidate:
    kind: int
    object_id: int
    source: object
    t: float
    end: float
    coordinates: tuple
    normal: tuple
    normal_valid: bool
    front: object = None
    before: int = 0
    after: int = 0


@dataclass(frozen=True)
class Pick:
    """A complete group at one depth or an empty status. No cross-object priority."""

    state: int
    group: tuple
    visited: int
    polynomials: int
    refined: bool
    _owner: object
    _generation: object
    _snapshot: object
    _ray: tuple
    _ordinal: int

    @property
    def travel(self):
        """Distance from the closed interval start in world units."""
        return (
            (self.group[0].t - self._ray[6]) * np.linalg.norm(self._ray[3:6])
            if self.group
            else np.inf
        )

    def check(self):
        if (
            self._generation is not self._owner.world._generation
            or self._snapshot is not self._owner._snapshot
        ):
            raise ValueError("stale pick")
        return self


def _rank(depths, a, b, p, left, right):
    # Odd keys denote exact mesh layers, even keys gaps. In an open
    # isolator the polynomial has one simple root, so a sign suffices.
    lo, hi = a + (b - a) * left, a + (b - a) * right
    i = bisect_left(depths, lo)
    while i < len(depths) and depths[i] <= hi:
        if lo == hi:
            return 2 * i + 1
        v = _value(p, (depths[i] - a) / (b - a))
        if not v:
            return 2 * i + 1
        if v * _value(p, left) < 0:
            break
        i += 1
    return 2 * i


def _unit(v):
    n = np.linalg.norm(v)
    return tuple(v / n if n else v), bool(n)


def _mesh(world, hit):
    t, source, j, front, w = hit
    row = world._by_id[source]
    solid = world.assets.solids[world._slots[row]]
    a, b, c = solid.x[solid.t[j]].astype(float) @ world._poses[row, :, :3].T
    normal, ok = _unit(np.cross(b - a, c - a))
    return Candidate(
        TRIANGLE, source, j, float(t), float(t), tuple(w), normal, ok, front
    )


class MixedPick:
    """Snapshot GridRays nodes explicitly after every edit, even same-address writes.

    Uses the exact retry of Rays for each pointer. The device grid event
    alone cannot certify absence of earlier crossings. No persistent cursor
    into mutable fields or dependence on rounded display depth.
    """

    def __init__(self, world, grid, object_id):
        self.world = world
        self.object_id = int(object_id)
        if self.object_id in world.ids:
            raise ValueError("grid and instance IDs must be distinct")
        self.refresh(grid)

    def refresh(self, grid):
        self._snapshot = None
        self._data = grid.x.to_numpy()
        self._mask = None if grid.mask is None else grid.mask.to_numpy()
        self._level = F(grid.level)
        self._sign = grid.sign
        self._axes = []
        for k, n in enumerate(self._data.shape):
            axis = np.float32(grid.first[k]) + np.arange(n, dtype="f") * np.float32(
                grid.step[k]
            )
            knots = list(map(F, map(float, axis)))
            upper = F(float(grid.upper[k]))
            if upper > knots[-1]:
                knots.append(upper)
            self._axes.append(knots)
        self._snapshot = object()

    def _events(self, row, depths, limit, cells, cost):
        o, d = row[:3], row[3:6]
        for a, b, idx in _partition(self._axes, o, d, *row[6:]):
            # Stop strictly beyond the bound. Do not shorten a cell, and
            # continue across knots while a coincident level is pending.
            if a > limit:
                return
            if cost[0] >= cells:
                yield a, EXHAUSTED
                return
            cost[0] += 1
            ids = np.ix_(
                *[(i, min(i + 1, n - 1)) for i, n in zip(idx, self._data.shape)]
            )
            box = self._data[ids]
            if not np.isfinite(box).all() or (
                self._mask is not None and not self._mask[ids].all()
            ):
                yield a, INVALID
                return
            if float(box.min()) > self._level or float(box.max()) < self._level:
                continue
            cost[1] += 1
            widths = [axis[i + 1] - axis[i] for axis, i in zip(self._axes, idx)]
            local = [
                (x + a * v - axis[i]) / h
                for x, v, axis, i, h in zip(o, d, self._axes, idx, widths)
            ]
            step = [(b - a) * v / h for v, h in zip(d, widths)]
            p = _restrict(box, self._level, local, step)
            plateau = not any(p)
            try:
                roots = [(F(0), F(0))] if plateau else list(_roots(p))
            except ArithmeticError:
                yield a, UNCERTAIN
                return
            for left, right in roots:
                rank = _rank(depths, a, b, p, left, right)
                u = (left + right) / 2
                t = a + u * (b - a)
                if rank % 2:
                    t = depths[rank // 2]
                    if b > a:
                        u = (t - a) / (b - a)
                before, after = (
                    _side(p, left)
                    if left == right
                    else (_sign(_value(p, left)), _sign(_value(p, right)))
                )
                before = before * self._sign if u > 0 else 0
                after = after * self._sign if u < 1 else 0
                end = b if plateau else t
                if plateau and a <= limit:
                    limit = max(limit, b)
                point = tuple(x + u * v for x, v in zip(local, step))
                gradient = [F(0)] * 3
                for corner in _CORNERS:
                    w = [x if j else 1 - x for x, j in zip(point, corner)]
                    for k, j in enumerate(corner):
                        gradient[k] += (
                            F(float(box[corner]))
                            * (2 * j - 1)
                            * w[k - 1]
                            * w[k - 2]
                            / widths[k]
                        )
                normal, ok = _unit(np.asarray(gradient, float))
                yield rank, (
                    t,
                    end,
                    Candidate(
                        LEVEL,
                        self.object_id,
                        idx,
                        float(t),
                        float(end),
                        tuple(map(float, point)),
                        normal,
                        ok,
                        before=before,
                        after=after,
                    ),
                )

    def first(self, rows, *, bounded=True, capacity=16, cells=4096, exact_budget=None):
        """One complete co-depth group per row. Budget counts host retries."""
        rays = Rays(self.world, rows)
        budget = len(rows) if exact_budget is None else _budget(exact_budget)
        return [
            self._pick(
                rays, i, 0, bounded, _budget(capacity), _budget(cells), i < budget
            )
            for i in range(len(rows))
        ]

    def next(self, previous, *, capacity=16, cells=4096):
        """Reject a whole group and replay by ordinal, never by displayed t."""
        if previous.check()._owner is not self or previous.state != HIT:
            raise ValueError("expected a successful pick on this binding")
        rays = Rays(self.world, np.array([previous._ray], "f"))
        return self._pick(
            rays,
            0,
            previous._ordinal + 1,
            False,
            _budget(capacity),
            _budget(cells),
            True,
        )

    def _pick(self, rays, i, ordinal, bounded, capacity, cells, retry):
        q = rays._q[i]
        cost = [0, 0]

        def result(state, group=()):
            return Pick(
                state,
                tuple(group),
                *cost,
                retry,
                self,
                rays._generation,
                self._snapshot,
                tuple(map(float, q)),
                ordinal,
            ).check()

        if not self._snapshot or not rays._generation or not q[3:6].any():
            return result(INVALID)
        if not retry:
            return result(UNCERTAIN)
        hits, _ = _exact(
            self.world,
            rays._modes,
            q,
            rays._boxes[i],
            (0, 0, -1, -1),
            rays._closed,
            capacity,
        )
        if len(hits) > capacity:
            return result(EXHAUSTED)
        depths = sorted({h[0] for h in hits})
        groups = {}
        for h in hits:
            key = (2 * bisect_left(depths, h[0]) + 1, 0)
            groups.setdefault(key, []).append(_mesh(self.world, h))
        row = tuple(map(F, map(float, q)))
        limit = depths[0] if bounded and depths else row[7]
        events = []
        for rank, event in self._events(row, depths, limit, cells, cost):
            if isinstance(event, int):
                return result(event)
            t, end, hit = event
            if events and t == events[-1][2]:
                old_rank, start, _, prev = events[-1]
                events[-1] = (
                    old_rank,
                    start,
                    end,
                    replace(prev, end=hit.end, after=hit.after),
                )
            else:
                events.append((rank, t, end, hit))
        for j, (rank, t, end, hit) in enumerate(events):
            kind = TOUCH
            if t < end:
                kind = LEVEL
            elif not hit.before or not hit.after:
                kind = ENDPOINT
            elif hit.before != hit.after:
                kind = ENTER if hit.after > 0 else EXIT
            key = (rank, 0 if rank % 2 else j)
            groups.setdefault(key, []).append(replace(hit, kind=kind))
        if ordinal >= len(groups):
            return result(MISS)
        group = groups[sorted(groups)[ordinal]]
        return result(HIT, group) if len(group) <= capacity else result(EXHAUSTED)
