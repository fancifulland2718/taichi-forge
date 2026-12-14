"""Binary coordinates in common integer units and closed triangle projection."""


from .homogeneous import _dot, _cross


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
