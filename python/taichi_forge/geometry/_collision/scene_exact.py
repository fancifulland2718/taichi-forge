"""Optional row-budgeted retry. Revisit the full candidate set, including overflows."""

from fractions import Fraction

import numpy as np

from .._core.homogeneous import _cross, _dot
from .._core.integer import _blocks, _ints, _sub, _units
from .sweep_exact import events


def _rays(vertices, faces, modes, row, scale, *, ratio=False):
    o, d, start, stop = row[:3], row[3:6], row[6], row[7]
    if not any(d):
        return
    for j, ids in enumerate(faces):
        if modes[j] == 0:
            continue
        x, y, z = (_sub(vertices[k], o) for k in ids)
        n = _cross(_sub(y, x), _sub(z, x))
        den = _dot(n, d)
        if not den or (modes[j] == 2 and den > 0):
            continue
        h = _dot(x, n)
        if not min(start * den, stop * den) <= scale * h <= max(start * den, stop * den):
            continue
        e = (_dot(_cross(y, z), d), _dot(_cross(z, x), d), _dot(_cross(x, y), d))
        if all(v * den >= 0 for v in e):
            depth = Fraction(h, den)
            t = depth if ratio else float(np.float32(float(depth)))
            yield 1, t, t, j, False, den < 0, [v / den for v in e]


def refine(world, q, limits, ids, ray, out):
    best = {}
    boxes = limits.reshape(-1, 2, 3)[ids]
    for source, slot, pose, (lo, hi) in zip(world.ids, world._slots, world._poses, world._limits.reshape(-1, 2, 3)):
        rows = ids[((boxes[:, 0] <= hi) & (boxes[:, 1] >= lo)).all(axis=1)]
        if not len(rows):
            continue
        solid = world.assets.solids[slot]
        x, t = solid.x, solid.t
        scale = max(_units(x) * _units(pose), _units(q[rows]))
        box, vertices, faces = next(_blocks(x, t, [(0, len(x), 0, len(t))], pose[None], scale))
        for i, row in zip(rows, _ints(q[rows], scale)):
            if ray:
                hits = _rays(vertices, faces, world.assets.visibility[slot], row, scale)
            else:
                r = row[6] + row[7]
                clear = any(a + r < b or a - r > c for a, (b, c) in zip(row[:3], box))
                state, l, h, j, tie, w, _ = events(
                    row[:3], row[3:6], row[6] + row[7], vertices, faces, known_clear=clear
                )
                hits = [(state, l, h, j, tie, False, w)] if state else []
            for state, l, h, j, tie, front, w in hits:
                key = h, int(source), j
                earlier = best.get(i)
                if earlier is None or key < earlier:
                    if earlier is not None:
                        tie |= out[i, 1] <= h
                        l = min(l, out[i, 1])
                    out[i, :10] = state, l, h, source, j, tie, front, *w
                    best[i] = key
                else:
                    out[i, 1] = min(l, out[i, 1])
                    if l <= earlier[0]:
                        out[i, 5] = 1
    for i in ids:
        if i not in best:
            out[i, :10] = 0, 1, 1, -1, -1, 0, 0, 0, 0, 0
