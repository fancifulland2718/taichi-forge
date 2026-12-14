"""Independent integer prefix checks for the two non-grazing sweep batches."""

from collections import deque
from fractions import Fraction as F


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def reached(field, start, end, radius):
    """Exact for decided rows. May raise on tangencies. No triangles or roots.

    The patch center is a feasible graph point. Project it onto the
    closed segment. The residual separates the entire patch only if
    all four corners pass a strict support test against both ends.
    """
    scale = max([field.unit, radius.denominator] + [z.denominator for z in start + end])
    p, q = [tuple(int(z * scale) for z in point) for point in (start, end)]
    v = _sub(q, p)
    vv = _dot(v, v)
    r = int(radius * scale)
    lo = [min(a, b) - r for a, b in zip(p, q)]
    hi = [max(a, b) + r for a, b in zip(p, q)]
    work = 0
    for j in range(field.rows - 1):
        for i in range(field.cols - 1):
            h = j * field.cols + i
            nodes = [
                tuple(int(float(z) * scale) for z in field.vertices[idx])
                for idx in (h, h + 1, h + field.cols, h + field.cols + 1)
            ]
            if any(
                min(axis) > b or max(axis) < a
                for axis, a, b in zip(zip(*nodes), lo, hi)
            ):
                continue
            a, b, c, d = nodes

            # Direct dyadic evaluation from the original four nodes.
            def point(x, y, n):
                w = ((n - x) * (n - y), x * (n - y), (n - x) * y, x * y)
                return tuple(
                    sum(u * z for u, z in zip(w, axis)) for axis in zip(a, b, c, d)
                )

            queue = deque([(0, 0, 1)])
            while queue:
                x, y, n = queue.popleft()
                work += 1
                if work > 100000 or n > 2**48:
                    raise ArithmeticError("unresolved reference")
                k = 4 * n * n
                w = _sub(point(2 * x + 1, 2 * y + 1, 2 * n), tuple(k * z for z in p))
                s = _dot(w, v)
                if s <= 0:
                    axis = w
                elif s >= k * vv:
                    axis = tuple(u - k * z for u, z in zip(w, v))
                else:
                    axis = tuple(u * vv - s * z for u, z in zip(w, v))
                    k *= vv
                norm = _dot(axis, axis)
                if norm <= (k * r) ** 2:
                    return True
                support = max(_dot(p, axis), _dot(q, axis))
                gap = (
                    min(
                        _dot(point(x + dx, y + dy, n), axis)
                        for dx in (0, 1)
                        for dy in (0, 1)
                    )
                    - n * n * support
                )
                if gap > 0 and gap * gap > (r * n * n) ** 2 * norm:
                    continue
                queue.extend(
                    (2 * x + dx, 2 * y + dy, 2 * n) for dx in (0, 1) for dy in (0, 1)
                )
    return False


def verify(field, rows, offset, results):
    def exact(values):
        return tuple(F(float(a)) for a in values)

    endpoints = midpoints = 0
    for row, hit in zip(rows, results):
        start, end = exact(row[:3]), exact(row[3:6])
        radius = F(float(row[6])) + F(offset)

        def at(t):
            return tuple(a + F(t) * (b - a) for a, b in zip(start, end))

        initial = reached(field, start, start, radius)
        whole = reached(field, start, end, radius)
        assert hit.state == (2 if initial else int(whole))
        if hit.state == 1:
            assert not reached(field, start, at(hit.lower), radius)
            assert reached(field, start, at(hit.upper), radius)
            assert 0 < hit.safe32 < hit.lower
            assert not reached(field, start, exact(hit.position32), radius)
        pair = initial or reached(field, end, end, radius)
        endpoints += pair
        midpoints += pair or reached(field, at(F(1, 2)), at(F(1, 2)), radius)
    return endpoints, midpoints


if __name__ == "__main__":
    import taichi_forge as ti
    from taichi_forge.geometry._terrain.heightfield import Heightfield
    from taichi_forge.geometry._terrain.heightfield_sweep import sweep

    from benchmarks.geometry_heightfield_threshold import examples

    ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
    for name, h, x, y, q in examples():
        f = Heightfield(h, x, y)
        for offset in (0.0, 0.01):
            out = sweep(f, q, offset).check()
            print(
                name,
                offset,
                len(q),
                verify(f, q, offset, out),
                sum(s.state > 0 for s in out),
            )
