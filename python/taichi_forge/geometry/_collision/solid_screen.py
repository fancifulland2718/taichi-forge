"""Optional two-sided occupancy screen. A hit never supplies a source feature."""

from dataclasses import dataclass, replace
from fractions import Fraction
from weakref import ref

import numpy as np

import taichi_forge as ti

from .._core.host import _budget, _freeze
from .._core.storage import _buffer
from .._processing.acd_cross import CrossSections
from .common import _D3, _I3, CLEAR, HIT, UNKNOWN
from .compound import Compound
from .solid import _distance, _validate


def _snapshot(parts):
    return tuple(
        (
            p.vertices.dtype,
            p.vertices.shape,
            p.vertices.tobytes(),
            p.triangles.dtype,
            p.triangles.shape,
            p.triangles.tobytes(),
            p.error_bound,
            p.source_faces,
        )
        for p in parts
    )


def _amplification(r):
    # ||R||_2^2 <= ||R^T R||_inf. Form the small Gram matrix exactly.
    a = np.array([[Fraction(float(v)) for v in row] for row in r], object)
    z = abs(a.T @ a).sum(1).max()
    f = np.sqrt(float(z))
    while Fraction(float(f)) ** 2 < z:
        f = np.nextafter(f, np.inf)
    return f


class CertifiedSections(CrossSections):
    """Retain the provenance of successful builds in this workspace only."""

    def __init__(self, topology, positions, *, max_error):
        super().__init__(topology, positions, max_error=max_error)
        self._source = _freeze(self.positions.astype("f")), _freeze(self.source_indices)
        self._receipts = {}

    def pack(self, groups, proposal, *, max_nodes):
        result = super().pack(groups, proposal, max_nodes=max_nodes)
        if result.status == "accepted":
            # Memoized hull buffers must never alias user-editable results.
            result = replace(
                result,
                pieces=tuple(
                    replace(p, vertices=p.vertices.copy(), triangles=p.triangles.copy()) for p in result.pieces
                ),
            )
            receipts, key = self._receipts, id(result)
            receipts[key] = ref(result, lambda _: receipts.pop(key, None)), _snapshot(result.pieces)
        return result

    def bind(self, instance, result, capacity, *, workers=1):
        """Only consume an unmodified result of this exact build and original shell."""
        record = self._receipts.get(id(result))
        x, t = self._source
        if (
            record is None
            or record[0]() is not result
            or record[1] != _snapshot(result.pieces)
            or not np.array_equal(x, instance.asset.x)
            or not np.array_equal(t, instance.asset.t)
        ):
            return Screen(instance)
        screen = Screen(instance)
        screen._install(result.pieces, capacity, workers)
        return screen


@ti.kernel
def _patch(
    x: ti.types.ndarray(_D3, 1),
    t: ti.types.ndarray(_I3, 1),
    faces: ti.types.ndarray(ti.i32, 1),
    offsets: ti.types.ndarray(ti.i32, 1),
    origin: _D3,
    extent: ti.f64,
    rows: ti.types.ndarray(ti.f32, 2),
    parts: ti.types.ndarray(ti.i32, 1),
    counts: ti.types.ndarray(ti.i32, 2),
):
    for i in range(rows.shape[0]):
        p = ti.Vector([ti.cast(rows[i, k], ti.f64) for k in ti.static(range(3))]) - origin
        r = ti.cast(rows[i, 3], ti.f64) + ti.cast(rows[i, 4], ti.f64)
        m = ti.max(extent, ti.abs(p).max())
        guard = (2.0**-41) * m * m
        part = parts[i]
        tests, hit = 0, 0
        for j in range(offsets[part], offsets[part + 1]):
            ids = t[faces[j]]
            # Keep the scalar and vector discards distinct on SPIR-V.
            lower, upper, weights = _distance(p, x[ids.x], x[ids.y], x[ids.z], guard)
            tests += 1
            # A single feasible point proves existence. All other cases
            # still require the complete BVH, including the membership test.
            if upper <= r * r - r * r * (2.0**-48):
                hit = 1
                break
        counts[i, 0], counts[i, 1] = hit, tests


def _screen(q, lo2, hi2, a, b):
    # Bounds apply to distances, not their squares. Round each operation
    # outward, including the independently stored radius and margin.
    threshold = q[:, 3].astype(float) + q[:, 4]
    lo = np.maximum(0.0, np.nextafter(np.nextafter(np.sqrt(lo2), 0.0) - a, -np.inf))
    hi = np.nextafter(np.nextafter(np.sqrt(hi2), np.inf) + b, np.inf)
    hi[(hi2 == 0) & (b == 0)] = 0.0
    return np.where(
        lo > np.nextafter(threshold, np.inf), CLEAR, np.where(hi <= np.nextafter(threshold, 0.0), HIT, UNKNOWN)
    ).astype(np.int32)


@dataclass(frozen=True)
class Screened:
    state: np.ndarray
    global_state: np.ndarray
    local_hits: np.ndarray
    local_tests: np.ndarray
    reviewed: np.ndarray
    refined: np.ndarray
    nodes: np.ndarray
    leaves: np.ndarray
    used_proxy: bool


class Screen:
    """One binding with a single replaceable proof cache. No global version counter."""

    def __init__(self, instance):
        self._source = instance
        self._proxy = None
        self._token = None
        self.payload_bytes = 0

    def _install(self, parts, capacity, workers):
        instance = self._source
        self._proxy = Compound(parts, capacity, instance.pose[None], workers=workers)
        scale = _amplification(instance.pose[:, :3])
        # _certify proves both directed solid distances for each cell.
        bounds = np.array([p.error_bound for p in parts])
        self._bounds = np.where(bounds == 0.0, 0.0, np.nextafter(bounds * scale, np.inf))
        self._bound = self._bounds.max()
        faces = np.array([i for p in parts for i in p.source_faces], np.int32)
        offsets = np.cumsum([0] + [len(p.source_faces) for p in parts], dtype=np.int32)
        self._offsets, self._faces = _buffer(ti.i32, offsets), _buffer(ti.i32, faces)
        self.payload_bytes = self._proxy.payload_bytes + offsets.nbytes + faces.nbytes

    def measure(self, rows):
        """Return a proxy result for its own consumers and an opaque reuse token."""
        q = _validate(rows)
        if self._proxy is None:
            raise ValueError("no matching occupancy certificate")
        h = self._proxy.nearest(q)
        self._cache = _freeze(q), _freeze(h.lower2), _freeze(h.upper2), _freeze(h.part)
        self._token = object()
        return h, self._token

    def classify(self, rows, *, reuse=None, local=False, review_budget=None, exact_budget=0):
        q = _validate(rows)
        n = len(q)
        limit = n if review_budget is None else _budget(review_budget)
        _budget(exact_budget)
        state = np.full(n, UNKNOWN, np.int32)
        used = False
        if self._proxy is not None:
            if reuse is None and n <= self._proxy.capacity:
                _, reuse = self.measure(q)
            if reuse is not None and reuse is self._token and np.array_equal(q, self._cache[0]):
                _, lo, hi, part = self._cache
                state = _screen(q, lo, hi, self._bound, self._bound)
                used = True
        global_state = state.copy()
        local_hits, reviewed, refined = np.zeros((3, n), bool)
        tests, nodes, leaves = np.zeros((3, n), np.int32)
        ids = np.flatnonzero(state == UNKNOWN)[:limit]
        u = self._source
        if used and local and len(ids):
            # The winning feasible point lies in this particular block.
            # Thus its upper distance to the source uses that cell's b.
            better = _screen(q[ids], lo[ids], hi[ids], self._bound, self._bounds[part[ids]])
            state[ids[better == HIT]] = HIT
            ids = ids[better != HIT]
            if len(ids):
                c = np.empty((len(ids), 2), np.int32)
                _patch(
                    u._vertices,
                    u.asset._faces,
                    self._faces,
                    self._offsets,
                    u.pose[:, 3].astype(float),
                    u._extent,
                    q[ids],
                    part[ids],
                    c,
                )
                tests[ids] = c[:, 1]
                state[ids[c[:, 0] == 1]] = HIT
                ids = ids[c[:, 0] != 1]
            local_hits[:] = (global_state == UNKNOWN) & (state == HIT)
        if len(ids):
            h = u.classify(q[ids], exact_budget=exact_budget)
            state[ids], reviewed[ids], refined[ids] = h.state, True, h.refined
            nodes[ids], leaves[ids] = h.nodes, h.leaves
        return Screened(state, global_state, local_hits, tests, reviewed, refined, nodes, leaves, used)
