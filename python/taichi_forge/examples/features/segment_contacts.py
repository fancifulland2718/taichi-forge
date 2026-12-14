"""Small-batch (source vertex, target] contact checks on a fixed host surface.

Both endpoints are original f32 coordinates. The inputs must come from one
snapshot. A CLEAR path only establishes material visibility when the caller
has already qualified the boundary and the target's membership.
"""

from fractions import Fraction

import numpy as np

if __package__:
    from .reference_visibility import BLOCKED, CLEAR, TOUCH, visibility
else:
    from reference_visibility import BLOCKED, CLEAR, TOUCH, visibility

RECHECK = 3
_UNCERTAIN = 2  # Sign filter only, outside {-1, 0, 1}.


def _check_area(tri):
    a, b, c = tri.transpose(1, 0, 2)
    e, f = b - a, c - a
    scale = abs(e).max(axis=1) * abs(f).max(axis=1)
    suspect = abs(np.cross(e, f)).max(axis=1) <= 32 * 2.0**-53 * scale
    for face in tri[suspect]:
        x, y, z = [[Fraction(float(value)) for value in point] for point in face]
        u = [j - i for i, j in zip(x, y)]
        v = [j - i for i, j in zip(x, z)]
        if all(u[i] * v[i - 1] == u[i - 1] * v[i] for i in range(3)):
            raise ValueError("degenerate triangle")


def _prepare(vertices, triangles, sources, targets):
    v, t, rows, q = map(np.asarray, (vertices, triangles, sources, targets))
    for x in (v, q):
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 3 or not len(x):
            raise ValueError("expected nonempty f32 triples")
        # Subnormals may flush during input conversion or box comparisons.
        mag = x.view(np.uint32) & 0x7FFFFFFF
        if np.any((mag >= 0x7F800000) | ((mag > 0) & (mag < 0x800000))):
            raise ValueError("expected finite normal f32 coordinates or zero")
    if t.ndim != 2 or t.shape[1] != 3 or not len(t) or rows.shape != (len(q),):
        raise ValueError("expected triangles and one source per target")
    for ids in (t, rows):
        if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(v):
            raise ValueError("invalid vertex index")
    tri = v[t]
    _check_area(tri.astype(np.float64))
    return v, t, rows, q, tri.min(axis=1), tri.max(axis=1)


def _sign(a, b, c):
    # Each triple product includes three coordinate differences. A path to
    # the result uses at most 3 subtractions, 2 products and 5 additions.
    # For f32 inputs no nonzero term can underflow or overflow in binary64.
    # 32u also covers rounding in the sum of magnitudes, u = 2^-53.
    x, y, z = a.T
    i, j, k = b.T
    u, v, w = c.T
    terms = (x * j * w, y * k * u, z * i * v, -z * j * u, -y * i * w, -x * k * v)
    value = sum(terms)
    bound = (32 * 2.0**-53) * sum(map(abs, terms))
    # A vanishing bound certifies structural zero. Cancellation does not.
    return np.where((bound > 0) & (abs(value) <= bound), _UNCERTAIN, np.sign(value)).astype(np.int8)


def _classify(o, q, abc):
    a, b, c = abc.transpose(1, 0, 2)
    s = _sign(a - o, b - o, c - o)
    t = _sign(a - q, b - q, c - q)
    result = np.zeros(len(s), np.int8)
    result[(s == _UNCERTAIN) | (t == _UNCERTAIN)] = RECHECK
    plane = np.flatnonzero((s == 0) & (t == 0))
    if len(plane):
        left = abc[plane].min(axis=1)
        right = abc[plane].max(axis=1)
        x, y = o[plane], q[plane]
        # A box contacted only at the start can be discarded even in plane.
        leaves = ((x == left) & (y < x)) | ((x == right) & (y > x))
        result[plane[~leaves.any(1)]] = RECHECK
    # A source on the plane and a target off it intersect only at t=0.
    ix = np.flatnonzero((s != 0) & (s != t) & (result == CLEAR))
    if len(ix):
        a, b, c = (abc[ix] - o[ix, None]).transpose(1, 0, 2)
        d = q[ix] - o[ix]
        signs = np.stack([_sign(d, a, b), _sign(d, b, c), _sign(d, c, a)])
        mixed = (signs.min(0) < 0) & (signs.max(0) > 0)
        touch = (t[ix] == 0) | (signs == 0).any(0)
        result[ix] = np.where(mixed, CLEAR, np.where(touch, TOUCH, BLOCKED))
        result[ix[(signs == _UNCERTAIN).any(0)]] = RECHECK
    return result


def _resolve(v, t, rows, q, result):
    pending = np.flatnonzero(result == RECHECK)
    for source in np.unique(rows[pending]):
        ix = pending[rows[pending] == source]
        result[ix] = visibility(v, t, source, q[ix])
    return result


def _overlaps(o, q, lo, hi):
    a, b = np.minimum(o, q), np.maximum(o, q)
    keep = (a[:, 0, None] <= hi[:, 0]) & (b[:, 0, None] >= lo[:, 0])
    for i in (1, 2):
        keep &= (a[:, i, None] <= hi[:, i]) & (b[:, i, None] >= lo[:, i])
    return np.nonzero(keep)


def segment_contacts(vertices, triangles, sources, targets):
    """Return one CLEAR, TOUCH or BLOCKED per pair in the input order."""
    v, t, rows, q, lo, hi = _prepare(vertices, triangles, sources, targets)
    result = np.zeros(len(q), np.int8)
    tri = v[t].astype(np.float64)
    # Limit the table and determinant work to at most max(65536, F) pairs.
    step = max(1, min(1024, 65536 // len(t)))
    for start in range(0, len(q), step):
        part = slice(start, start + step)
        j, k = _overlaps(v[rows[part]], q[part], lo, hi)
        i = start + j
        codes = _classify(v[rows[i]].astype(np.float64), q[i].astype(np.float64), tri[k])
        np.maximum.at(result, i, codes)
    result[(v[rows] == q).all(1)] = TOUCH
    return _resolve(v, t, rows, q, result)
