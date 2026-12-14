"""Private finite-ray pages on _scene.Instances. No renderer or material state."""

from dataclasses import dataclass
from heapq import nsmallest
from types import SimpleNamespace

import numpy as np

import taichi_forge as ti

from .._collision.compound import _I3, _stored
from .._core.integer import _blocks, _ints, _units
from .._collision.scene import _MAP, _PAIR, _V, _outward, _pick
from .._collision.scene_exact import _rays
from .._core.host import _budget, _freeze
from .._collision.sweep import _clip

UNKNOWN, MISS, HIT = -1, 0, 1


@ti.func
def _insert(out: ti.template(), i, count, t, error, source, j, front, w):
    # Only the nearest K sorted records survive. An overlapping comparison
    # invalidates the whole row, including contenders discarded before retry.
    capacity = out.shape[1]
    slot = ti.min(count, capacity)
    doubt = 0
    while slot > 0:
        prev = out[i, slot - 1, 0]
        if ti.abs(t - prev) <= error + out[i, slot - 1, 1]:
            doubt = 1
        if prev <= t:
            break
        if slot < capacity:
            for k in ti.static(range(8)):
                out[i, slot, k] = out[i, slot - 1, k]
        slot -= 1
    if slot < capacity:
        out[i, slot, 0], out[i, slot, 1] = t, error
        out[i, slot, 2], out[i, slot, 3], out[i, slot, 4] = source, j, front
        for k in ti.static(range(3)):
            out[i, slot, k + 5] = w[k]
    return doubt


@ti.kernel
def _traverse(
    index: ti.template(),
    spans: ti.types.ndarray(_PAIR, 1),
    maps: ti.types.ndarray(_MAP, 1),
    x: ti.types.ndarray(_V, 1),
    faces: ti.types.ndarray(_I3, 1),
    leaves: ti.types.ndarray(ti.i32, 1),
    bounds: ti.types.ndarray(_V, 1),
    visibility: ti.types.ndarray(ti.i32, 1),
    modes: ti.types.ndarray(ti.i32, 1),
    q: ti.types.ndarray(ti.f32, 2),
    ranges: ti.types.ndarray(_V, 1),
    after: ti.types.ndarray(ti.f64, 2),
    out: ti.types.ndarray(ti.f64, 3),
    stats: ti.types.ndarray(ti.i32, 2),
    any_hit: ti.i32,
):
    for i in range(q.shape[0]):
        origin = ti.Vector([ti.cast(q[i, k], ti.f64) for k in ti.static(range(3))])
        d = ti.Vector([ti.cast(q[i, k + 3], ti.f64) for k in ti.static(range(3))])
        start, stop = ti.cast(q[i, 6], ti.f64), ti.cast(q[i, 7], ti.f64)
        count, doubt, done, top, placements, nodes, tests = 0, 0, 0, 0, 0, 0, 0
        cursor = 1
        while cursor and done == 0:
            hit = index.next_overlap(cursor, ranges[2 * i], ranges[2 * i + 1])
            cursor = hit.cursor
            top += hit.visited
            row = hit.row
            if row >= 0:
                policy = modes[row]
                if policy != 0:
                    placements += 1
                    base, n = spans[row][0], spans[row][1]
                    pose = ti.cast(maps[row], ti.f64)
                    R = ti.Matrix([[pose[j, k] for k in ti.static(range(3))] for j in ti.static(range(3))])
                    shift = ti.Vector([pose[k, 3] for k in ti.static(range(3))])
                    o = origin - shift
                    p, v = o + start * d, (stop - start) * d
                    offset = 4 * base
                    extent = 8.0 * ti.cast(ti.max(ti.abs(bounds[offset + 2]), ti.abs(bounds[offset + 3])).max(), ti.f64)
                    m = ti.max(extent, ti.abs(o).max(), 2.0**-40, ti.max(ti.abs(start), ti.abs(stop)) * ti.abs(d).max())
                    pad = m * 2.0**-40
                    guard = m * pad
                    node = 1
                    while node and done == 0:
                        nodes += 1
                        a0 = ti.cast(bounds[offset + 2 * node], ti.f64)
                        a1 = ti.cast(bounds[offset + 2 * node + 1], ti.f64)
                        center = R @ ((a0 + a1) * 0.5)
                        half = ti.abs(R) @ ((a1 - a0) * 0.5)
                        left, right = _clip(p, v, center - half, center + half, ti.cast(0.0, ti.f64), pad)
                        if left <= right and node < n:
                            node *= 2
                        else:
                            if left <= right:
                                j = leaves[base + node - n]
                                mode = visibility[base + j]
                                if mode != 0 and not (hit.source == after[i, 2] and j == after[i, 3]):
                                    tests += 1
                                    ids = faces[base + j]
                                    a = R @ ti.cast(x[ids[0]], ti.f64)
                                    b = R @ ti.cast(x[ids[1]], ti.f64)
                                    c = R @ ti.cast(x[ids[2]], ti.f64)
                                    status, t, w, front = _pick(
                                        o, d, a, b, c, start, stop, ti.max(policy, mode), m, guard
                                    )
                                    if status < 0:
                                        doubt += 1
                                    elif status == 1:
                                        # Guard the ratio comparison independently of
                                        # the displayed f32 depth. Endpoints within
                                        # the sign guard were already sent to retry.
                                        denom = ti.abs((b - a).cross(c - a).dot(d))
                                        error = 32.0 * guard * m / denom
                                        if after[i, 2] >= 0 and ti.abs(t - after[i, 0]) <= error + after[i, 1]:
                                            doubt += 1
                                        elif after[i, 2] < 0 or t > after[i, 0]:
                                            doubt += _insert(out, i, count, t, error, hit.source, j, front, w)
                                            count += 1
                                            if any_hit:
                                                done = 1
                            while node & 1:
                                node >>= 1
                            if node:
                                node += 1
        stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3] = top, placements, nodes, tests
        stats[i, 4], stats[i, 5], stats[i, 6] = count, doubt, done


def _triangles(world, slot, pose, row):
    s = world.assets.solids[slot]
    scale = max(_units(s.x) * _units(pose), _units(row))
    _, vertices, faces = next(_blocks(s.x, s.t, [(0, len(s.x), 0, len(s.t))], pose[None], scale))
    return vertices, faces, _ints(row[None], scale)[0], scale


def _exact(world, modes, q, box, after, closed, k):
    # Recompute the cursor's exact rational depth from its original identity.
    # Only one transformed asset and at most K+1 winners are live at once.
    key = None
    if after[2] >= 0:
        source, j = map(int, after[2:])
        row = world._by_id[source]
        vertices, faces, ray, scale = _triangles(world, world._slots[row], world._poses[row], q)
        t = next(_rays(vertices, [faces[j]], [1], ray, scale, ratio=True))[1]
        key = t, source, j

    def candidates():
        for source, slot, pose, (lo, hi), mode in zip(
            world.ids, world._slots, world._poses, world._limits.reshape(-1, 2, 3), modes
        ):
            if not mode or np.any(lo > box[1]) or np.any(hi < box[0]):
                continue
            vertices, faces, ray, scale = _triangles(world, slot, pose, q)
            flags = world.assets.visibility[slot]
            for _, t, _, face, _, front, w in _rays(vertices, faces, flags, ray, scale, ratio=True):
                if mode == 2 and not front:
                    continue
                if (not closed[0] and t * scale == ray[6]) or (not closed[1] and t * scale == ray[7]):
                    continue
                if key is None or (t, int(source), face) > key:
                    yield t, int(source), face, front, w

    return nsmallest(k + 1, candidates()), key


@dataclass(frozen=True)
class Page:
    """Rows are indexed by original ray number. Only columns below count are valid.

    state -1 needs retry, 0 is a proved miss after the cursor, 1 has hits.
    more means the ordered prefix is valid but incomplete. early records
    existential success only. visits counts top nodes, placements, local nodes,
    triangles, candidate hits, doubts and early stops on the device pass.
    """

    rows: np.ndarray
    state: np.ndarray
    count: np.ndarray
    more: np.ndarray
    refined: np.ndarray
    same_depth: np.ndarray  # Equal to preceding record, including across page boundaries.
    visits: np.ndarray
    _hits: np.ndarray
    _query: object
    _before: np.ndarray
    _existential: bool

    @property
    def depth(self):
        return self._hits[:, :, 0]

    @property
    def instance(self):
        return self._hits[:, :, 2].astype("i")

    @property
    def face(self):
        return self._hits[:, :, 3].astype("i")

    @property
    def front(self):
        return self._hits[:, :, 4].astype(bool)

    @property
    def weights(self):
        return self._hits[:, :, 5:]

    @property
    def early(self):
        return self.visits[:, 6] != 0

    def interpolate(self, corners):
        # Keep the original corner order and the existing stale-world check.
        flat = SimpleNamespace(
            instance=self.instance.ravel(),
            face=self.face.ravel(),
            weights=self.weights.reshape(-1, 3),
            state=self._hits[:, :, 0].ravel(),
            _generation=self._query._generation,
        )
        values = self._query.world.interpolate(flat, corners)
        return values.reshape(*self.depth.shape, *values.shape[1:])


class Rays:
    """Finite f32 rays on one generation. Optional instance filters in storage order.

    Mode 0 excludes, 1 inherits the asset's per-face flags, 2 additionally
    requires a front face. Inclusive ends by default. Each source triangle is
    delivered separately, including shared edges and coincident instances.
    """

    def __init__(self, world, rows, *, modes=None, closed=(True, True)):
        q = _stored(rows)
        if q.ndim != 2 or q.shape[1] != 8 or not 0 < len(q) < 2**24 or np.any(q[:, 6] > q[:, 7]):
            raise ValueError("expected nonempty finite (n,8) rays and ordered intervals")
        flags = np.ones(len(world.ids), "i") if modes is None else np.asarray(modes)
        if flags.shape != world.ids.shape or flags.dtype.kind not in "iu" or flags.min() < 0 or flags.max() > 2:
            raise ValueError("expected one 0/1/2 flag per instance")
        if len(closed) != 2 or not all(isinstance(v, (bool, np.bool_)) for v in closed):
            raise ValueError("expected two endpoint flags")
        self.world, self._generation = world, world._generation
        self._modes, self._closed = _freeze(flags.astype("i")), tuple(closed)
        self._q = _freeze(q)
        o, d = q[:, :3].astype(float), q[:, 3:6].astype(float)
        a, b = d * q[:, 6:7], d * q[:, 7:8]
        self._boxes = _outward(o + np.minimum(a, b), o + np.maximum(a, b), abs(o) + np.maximum(abs(a), abs(b))).reshape(
            -1, 2, 3
        )

    def nearest(self, *, exact_budget=0):
        return self.page(1, exact_budget=exact_budget)

    def occluded(self, *, exact_budget=0):
        """The returned state is existential. Never infer a nearest ID from it."""
        return self._run(1, exact_budget, None, None, True)

    def page(self, size, *, previous=None, active=None, exact_budget=0):
        """Continue only incomplete or pending rows. active is an optional
        boolean mask over the preceding page, e.g. to stop after acceptance.
        Returns None when there is no work left.
        """
        return self._run(size, exact_budget, previous, active, False)

    def _run(self, size, budget, previous, active, any_hit):
        world = self.world
        if self._generation is None or world._generation is not self._generation:
            raise ValueError("stale ray binding")
        size, budget = _budget(size), _budget(budget)
        if not 1 <= size <= 64:
            raise ValueError("expected a page size from 1 to 64")
        if previous is None:
            if active is not None:
                raise ValueError("active mask needs a page")
            rows = np.arange(len(self._q), dtype="i")
            after = np.zeros((len(rows), 4))
            after[:, 2:] = -1
        else:
            if previous._query is not self or previous._existential:
                raise ValueError("foreign or unordered cursor")
            keep = previous.more | (previous.state == UNKNOWN)
            if active is not None:
                mask = np.asarray(active)
                if mask.dtype != bool or mask.shape != keep.shape:
                    raise ValueError("expected a boolean page mask")
                keep &= mask
            if not keep.any():
                return None
            rows = previous.rows[keep]
            after = previous._before[keep]
            more = previous.more[keep]
            after[more] = previous._hits[keep][more, -1, :4]
        n = len(rows)
        if n * size >= 2**27:
            raise ValueError("split this batch into smaller ray groups")
        q, boxes = self._q[rows], self._boxes[rows]
        out = np.zeros((n, size, 8))
        stats = np.zeros((n, 7), "i")
        _traverse(
            world._index,
            world._spans,
            world._maps,
            *world.assets._args,
            self._modes,
            q,
            boxes.reshape(-1, 3),
            after,
            out,
            stats,
            int(any_hit),
        )
        uncertain = (stats[:, 5] > 0) & (stats[:, 6] == 0)
        count = np.minimum(stats[:, 4], size)
        more = stats[:, 4] > size
        refined = np.zeros(n, bool)
        same = np.zeros((n, size), bool)
        for i in np.flatnonzero(uncertain)[:budget]:
            hits, key = _exact(world, self._modes, q[i], boxes[i], after[i], self._closed, size)
            more[i] = len(hits) > size and not any_hit
            count[i] = min(size, len(hits))
            for j, (depth, source, face, front, w) in enumerate(hits[:size]):
                same[i, j] = depth == hits[j - 1][0] if j else key is not None and depth == key[0]
                out[i, j] = float(depth), 0.0, source, face, front, *w
            refined[i] = True
        pending = uncertain & ~refined
        count[pending] = 0
        more[pending] = False
        state = np.where(pending, UNKNOWN, count > 0).astype("i")
        invalid = np.arange(size)[None, :] >= count[:, None]
        out[invalid] = np.array([np.inf, 0.0, -1, -1, 0.0, 0.0, 0.0, 0.0])
        return Page(
            _freeze(rows),
            _freeze(state),
            _freeze(count),
            _freeze(more),
            refined,
            same,
            stats,
            _freeze(out),
            self,
            _freeze(after),
            any_hit,
        )
