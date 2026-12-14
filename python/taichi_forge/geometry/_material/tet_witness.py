"""Private, synchronous transfer of frozen contact witnesses to Tet4 nodes."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .._core.host import _budget, _freeze


@dataclass(frozen=True)
class Witness:
    owner: object
    target: object
    topology: object
    epoch: object
    piece: int
    source: int
    cell: int
    boundary_face: int
    barycentric: tuple
    source_weights: tuple
    nodes: tuple
    weights: tuple
    point: tuple
    normal: tuple
    gap: float


_EPS = 32 * np.finfo(float).eps


def _same(a, b):
    # Duplicate incidence, not contact clustering. Only allow roundoff in
    # composing identical rows. Never discard a small positive support.
    return (
        (a.owner, a.target, a.nodes) == (b.owner, b.target, b.nodes)
        and a.topology is b.topology
        and a.epoch is b.epoch
        and abs(a.gap - b.gap) <= _EPS * max(abs(a.gap), abs(b.gap))
        and np.allclose(a.normal, b.normal, rtol=0, atol=_EPS)
        and np.allclose(a.weights, b.weights, rtol=0, atol=_EPS)
    )


def distinct(witnesses, *, capacity):
    """Bound raw input before removing identical contacts in canonical order."""
    limit = _budget(capacity)
    rows = []
    for row in witnesses:
        if len(rows) >= limit:
            raise ValueError("witness capacity exceeded")
        rows.append(row)
    out = []
    for row in sorted(rows, key=lambda r: (r.source, r.cell, r.piece, r.barycentric)):
        if not any(_same(row, prev) for prev in out):
            out.append(row)
    return out


class WitnessFrame:
    """One owner and one pose of a material binding. No concurrent mutations.

    Refresh for each step, including after resetting a solver to an earlier
    configuration. Use corners=True only for a stream of independently located
    triples in source order (the corner-only control).
    """

    def __init__(self, binding, mesh, owner, *, corners=False):
        if binding.triangles == corners or len(binding.cells) % 3:
            raise ValueError("expected split triangles or explicit corner triples")
        self.binding = binding
        self.owner = owner
        self.refresh(mesh)

    def refresh(self, mesh):
        self._epoch = None
        self._positions = _freeze(self.binding._validated_positions(mesh))
        self.triangles = _freeze(self.binding.gather(self._positions).reshape(-1, 3, 3))
        self._epoch = object()

    def witness(self, piece, barycentric, normal, gap, target):
        """Compose the current finite triangle coordinates with both reference maps."""
        i = index(piece)
        if self._epoch is None or not 0 <= i < len(self.triangles):
            raise ValueError("invalid frame or piece")
        b = self.binding
        w = np.asarray(barycentric, float)
        n = np.asarray(normal, float)
        if w.shape != (3,) or not np.isfinite(w).all() or w.min() < 0 or abs(w.sum() - 1) > 2e-7:
            raise ValueError("invalid triangle weights")
        if n.shape != (3,) or not abs(np.linalg.norm(n) - 1) < 1e-6 or not np.isfinite(float(gap)):
            raise ValueError("invalid contact direction or gap")
        w = w / w.sum()
        j = 3 * i
        sl = slice(j, j + 3)
        row = {}
        for k, value in zip(b.indices[sl].flat, (w[:, None] * b.weights[sl]).flat):
            if value:
                row[int(k)] = row.get(int(k), 0.0) + float(value)
        nodes = tuple(sorted(row))
        return Witness(
            self.owner,
            target,
            b._topology,
            self._epoch,
            i,
            int(b.source[j]) if b.triangles else i,
            int(b.cells[j]) if b.triangles else -1,
            int(b.boundary_face[j]),
            tuple(w),
            tuple(w @ b.source_weights[sl] if b.triangles else w),
            nodes,
            tuple(row[k] for k in nodes),
            tuple(w @ self.triangles[i]),
            tuple(n),
            float(gap),
        )

    def _check(self, mesh, rows):
        if self._epoch is None or any(r.epoch is not self._epoch for r in rows):
            raise ValueError("stale witness")
        if mesh._topology is not self.binding._topology or not np.array_equal(
            mesh.positions.to_numpy(), self._positions
        ):
            self._epoch = None
            raise ValueError("stale pose or topology")

    def transfer(self, mesh, rows, velocities, impulses):
        """Host reference. Leave prescribed velocities in the input and reactions in the output."""
        rows = tuple(rows)
        self._check(mesh, rows)
        v, f = np.asarray(velocities, float), np.asarray(impulses, float)
        if v.shape != self._positions.shape or f.shape != (len(rows), 3):
            raise ValueError("expected one velocity per node and one impulse per witness")
        values = np.empty_like(f)
        nodal = np.zeros_like(v)
        for i, r in enumerate(rows):
            ids = list(r.nodes)
            values[i] = r.weights @ v[ids]
            nodal[ids] += np.outer(r.weights, f[i])
        return values, nodal

    def scatter_add(self, mesh, rows, impulses, out, scratch):
        """Scatter through the existing device transpose, using caller-owned corner scratch."""
        rows = tuple(rows)
        self._check(mesh, rows)
        f = np.asarray(impulses, "f")
        if f.shape != (len(rows), 3) or scratch is out or scratch is mesh.positions or out is mesh.positions:
            raise ValueError("invalid impulses or aliased storage")
        self.binding._check(out, scratch)
        corners = np.zeros((len(self.triangles), 3, 3), "f")
        for r, impulse in zip(rows, f):
            corners[r.piece] += np.outer(r.barycentric, impulse)
        scratch.from_numpy(corners.reshape(-1, 3))
        self.binding.scatter_add(mesh, scratch, out)
