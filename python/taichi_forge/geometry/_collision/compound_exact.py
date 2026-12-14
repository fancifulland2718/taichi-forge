"""Small, opt-in CPU batch for straddling intervals and source rechecks."""

from fractions import Fraction

import numpy as np

from .._core.integer import _blocks, _ints, _triangle, _units



def _closest(q, x, t, solid):
    best = None
    outside = False
    for i, (a, b, c) in enumerate(t):
        h, num, den, w, n = _triangle(q, x[a], x[b], x[c])
        outside |= h > 0
        if best is None or num * best[1] < best[0] * den:
            best = num, den, i, w, n
    if solid and not outside:
        return 0, 1, -1, (0, 0, 0), None
    return best


def refine(x, t, spans, poses, queries, indices, out):
    """Only these indices incur CPU enumeration. Never count it as device work."""
    rows = queries[indices]
    scale = max(_units(x) * _units(poses), _units(rows))
    blocks = list(_blocks(x, t, spans, poses, scale))
    for i, row in zip(indices, _ints(rows, scale)):
        q = row[:3]
        best = None
        for j, (bounds, vertices, faces) in enumerate(blocks):
            box2 = sum(max(0, a - u, u - b) ** 2 for u, (a, b) in zip(q, bounds))
            if best and box2 * best[1] > best[0]:
                continue
            num, den, f, w, _ = _closest(q, vertices, faces, True)
            if best is None or num * best[1] < best[0] * den:
                best = num, den, j, f, w
                tied = False
            elif num * best[1] == best[0] * den:
                tied = True
        num, den, j, f, w = best
        out[i, 0] = int(num <= den * (row[3] + row[4]) ** 2)
        z = float(Fraction(num, den * scale**2))
        out[i, 3:5] = (np.nextafter(z, 0.0), np.nextafter(z, np.inf)) if num else (0.0, 0.0)
        out[i, 5:9] = j, f, int(tied), 0.0
        out[i, 9:12] = [v / den for v in w]
        out[i, 12:15] = 0
        out[i, 15:18] = queries[i, :3]
        if f >= 0:
            _, vertices, faces = blocks[j]
            out[i, 15:18] = [sum(l * vertices[v][k] for l, v in zip(w, faces[f])) / (den * scale) for k in range(3)]
            out[i, 12:15] = [
                (q[k] * den - sum(l * vertices[v][k] for l, v in zip(w, faces[f]))) / (den * scale) for k in range(3)
            ]


def source_witness(vertices, triangles, point):
    """Nearest original triangle in *source coordinates*, not a proxy label.

    Returns source row, barycentrics, winding normal and squared distance.
    Lowest row wins exact ties. No solid-membership test, even inside a shell.
    """
    x, t, p = np.asarray(vertices), np.asarray(triangles), np.asarray(point)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or p.shape != (3,)
        or t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "iu"
        or not len(t)
        or np.any(t < 0)
        or np.any(t >= len(x))
    ):
        raise ValueError("expected source triangle mesh and one point")
    s = max(_units(x), _units(p))
    num, den, i, w, n = _closest(_ints(p[None], s)[0], _ints(x, s), t.tolist(), False)
    normal = np.array([a / max(map(abs, n)) for a in n])
    return i, np.array([v / den for v in w]), normal / np.linalg.norm(normal), float(Fraction(num, den * s * s))
