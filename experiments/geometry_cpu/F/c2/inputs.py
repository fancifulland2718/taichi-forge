"""Seed-dependent meshes with exact intrinsic distances in the triangle metric."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    source: int
    exact: np.ndarray
    name: str

    def digest(self):
        h = sha256()
        for a in [self.vertices, self.faces, np.array([self.source], dtype='<i8')]:
            h.update(a.dtype.str.encode('ascii'))
            h.update(str(a.shape).encode('ascii'))
            h.update(np.ascontiguousarray(a).view(np.uint8))
        return h.hexdigest()


def _squares(m, n, wrap, rng):
    # Both possible triangulations preserve orientation and intrinsic metric.
    i, j = np.indices((n - 1, m if wrap else m - 1)).reshape(2, -1)
    a = i * m + j
    b = i * m + ((j + 1) % m)
    c, d = a + m, b + m
    diag = rng.random(a.size) > 0.5
    t0 = np.column_stack((a, b, np.where(diag, d, c)))
    t1 = np.column_stack((np.where(diag, a, b), d, c))
    return np.vstack((t0, t1)).astype(np.int32)


def _rectangle(s, rng):
    # Uniformly bounded jitter away from boundaries, exact geodesic is a
    # straight segment as the boundary remains convex.
    aspect = rng.uniform(.9, 1.12)
    uv = np.indices((s, s))[::-1].reshape(2, -1).T.copy().astype('f8')
    interior = np.all((uv > 0) & (uv < s - 1), axis=1)
    uv[interior] += rng.uniform(-.08, .08, (interior.sum(), 2))
    uv *= np.array([aspect, 1 / aspect]) / (s - 1)
    tri = _squares(s, s, False, rng)
    i, j = rng.integers(3 * s // 8, (5 * s // 8) + 1, size=2)
    src = int(i * s + j)
    pts = np.column_stack((uv, np.zeros(len(uv))))
    return pts, tri, src, np.linalg.norm(uv - uv[src], axis=1)


def _tube(m, n, radius, rng):
    # Straight prisms of random-width panels. Arc distances use the sum
    # of CHORD lengths, not the circumferential distance of a smooth cylinder.
    spans = rng.uniform(.65, 1.35, m)
    angles = 2 * np.pi * np.r_[0., np.cumsum(spans[:-1])] / spans.sum()
    xy = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    chords = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    ux = np.r_[0., np.cumsum(chords[:-1])]
    z = np.r_[0., np.cumsum(rng.uniform(.62, 1.34, n - 1) * chords.mean())]
    v = np.column_stack((np.tile(xy, (n, 1)), np.repeat(z, m)))
    tri = _squares(m, n, True, rng)
    return v, tri, ux, z, chords.sum()


def _disconnected(s, rng):
    # The tubes have nearly touching walls but no shared indices. Permuting
    # vertices prevents solvers from relying on contiguous active vertices.
    r1 = rng.uniform(.13, .2)
    r2 = r1 * rng.uniform(.6, 1.25)
    n = s * 3 // 4
    x, f, u, z, width = _tube(s, n, r1, rng)
    y, g, *_ = _tube(s, s - n, r2, rng)
    y += (r1 + r2 + 1e-6, 0, z[n // 3])
    points = np.vstack((x, y))
    faces = np.vstack((f, g + len(x)))
    i = rng.integers(n // 3, n * 2 // 3 + 1)
    j = rng.integers(s)
    src = int(i * s + j)
    phase = np.abs(u - u[j])
    d = np.hypot(np.minimum(phase, width - phase)[None, :], (z - z[i])[:, None])
    exact = np.r_[d.ravel(), np.full(len(y), np.inf)]
    p = rng.permutation(len(points))
    inv = np.argsort(p)
    return points[p], inv[faces], int(inv[src]), exact[p]


def generate(size=256, family='regular', seed=17):
    s = int(np.sqrt(size))
    if s * s != size or s < 8 or s % 4:
        raise ValueError('size must be a square, grid side >=8 and divisible by 4')
    if family not in ('regular', 'hard'):
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    make = _rectangle if family == 'regular' else _disconnected
    pts, tri, src, exact = make(s, rng)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.linalg.det(q)
    scale = rng.uniform(.68, 1.42)
    pts = scale * pts @ q + rng.uniform(-7., 7., 3)
    tri = tri[rng.permutation(len(tri))]
    return Mesh(np.ascontiguousarray(pts), np.ascontiguousarray(tri, dtype='i4'),
                src, scale * exact, f'C2-{size}-{family}-{seed}')
