"""Small, opt-in CPU batch for straddling intervals and source rechecks."""

from fractions import Fraction

import numpy as np

from ._acd import _cross, _dot


def _units(a):
    return max(float(z).as_integer_ratio()[1] for z in a.flat)


def _ints(rows, scale):
    def lift(v):
        n, d = float(v).as_integer_ratio()
        return n * (scale // d)

    return [tuple(map(lift, row)) for row in rows]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _triangle(q, a, b, c):
    # All distances are in squared integer grid units. Delay division until
    # a winner is known, including at a shared edge or vertex.
    e, f, r = _sub(b, a), _sub(c, a), _sub(q, a)
    n = _cross(e, f)
    d = _dot(n, n)
    if not d:
        raise ValueError("degenerate source triangle")
    h = _dot(r, n)
    v, w = _dot(_cross(r, f), n), _dot(_cross(e, r), n)
    if v >= 0 and w >= 0 and v + w <= d:
        return h, h * h, d, (d - v - w, v, w), n
    best = None
    tri = a, b, c
    for i in range(3):
        j = (i + 1) % 3
        edge, delta = _sub(tri[j], tri[i]), _sub(q, tri[i])
        den = _dot(edge, edge)
        s = _dot(edge, delta)
        t = max(0, min(s, den))
        num = _dot(delta, delta) * den - t * (2 * s - t)
        if best is None or num * best[1] < best[0] * den:
            weights = [0, 0, 0]
            weights[i], weights[j] = den - t, t
            best = num, den, tuple(weights)
    return h, *best, n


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


def _blocks(x, t, spans, poses, scale):
    sx, sr = _units(x), _units(poses)
    vertices = _ints(x, sx)
    for pose in poses:
        r = _ints(pose[:, :3], sr)
        shift = _ints(pose[:, 3][None], scale)[0]
        world = [tuple(_dot(row, v) * (scale // (sx * sr)) + s for row, s in zip(r, shift)) for v in vertices]
        for a, b, c, d in spans:
            cloud = world[a:b]
            box = tuple((min(column), max(column)) for column in zip(*cloud))
            yield box, world, t[c:d].tolist()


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
