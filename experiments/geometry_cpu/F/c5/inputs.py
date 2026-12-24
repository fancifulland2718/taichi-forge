from dataclasses import dataclass
from hashlib import sha256
import numpy as np


@dataclass(frozen=True)
class Surface:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    uniforms: np.ndarray
    radius: float
    origin: np.ndarray
    frame: np.ndarray
    dimensions: np.ndarray
    layer_id: np.ndarray

    def digest(self):
        h = sha256()
        for array in (self.vertices, self.faces, self.uniforms,
                      np.array([self.radius], dtype='<f8')):
            h.update(array.dtype.str.encode())
            h.update(str(array.shape).encode())
            h.update(np.ascontiguousarray(array).view(np.uint8))
        return h.hexdigest()

    def uv(self, p):
        return ((p - self.origin) @ self.frame[:2].T) / self.dimensions


def _panel(cells, dimensions, z, hard, rng):
    if hard:
        step = np.exp(rng.uniform(-5.5, .8, (cells, 2)))
    else:
        step = rng.uniform(.75, 1.25, (cells, 2))
    uv = np.vstack((np.zeros(2), np.cumsum(step, axis=0)))
    uv = uv * dimensions[None, :] / uv[-1]
    x, y = np.meshgrid(uv[:, 0], uv[:, 1])
    vertices = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))
    n = cells + 1
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b, c, d = a+1, a+n, a+n+1
    diagonal = rng.random(len(a)) < .5
    f = np.vstack((np.column_stack((a, b, np.where(diagonal, d, c))),
                   np.column_stack((np.where(diagonal, a, b), d, c))))
    if hard:
        # Add exactly zero-area faces deliberately, including CDF plateaus.
        u = rng.choice(a, max(4, len(a)//64))
        zeros = np.column_stack((u, u, u+1))
        f = np.vstack((f, zeros))
    return vertices, f


def generate(n=1024, family='regular', seed=17):
    if family not in ('regular', 'hard') or n <= 0:
        raise ValueError('invalid input size or family')
    rng = np.random.default_rng(seed)
    hard = family == 'hard'
    nlayers = 2 if hard else 1
    dim = rng.uniform(.78, 1.32, 2)
    cells = max(8, int(np.sqrt(n / (8 * nlayers))))
    radius = float(1.15 * np.sqrt(np.prod(dim) * nlayers / n))
    gap = rng.uniform(.35, .66) * radius
    vertices, indices, lids = [], [], []
    count = 0
    for layer in range(nlayers):
        v, f = _panel(cells, dim, layer*gap, hard, rng)
        vertices.append(v)
        indices.append(f+count)
        lids.append(np.full(len(f), layer, np.int32))
        count += len(v)
    frame, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    origin = rng.uniform(-9., 9., 3)
    p = np.vstack(vertices) @ frame + origin
    ids = np.hstack(lids)
    perm = rng.permutation(len(ids))
    tri = np.ascontiguousarray(np.vstack(indices)[perm], dtype=np.int32)
    uniforms = rng.random((n, 3), dtype=np.float64)
    return Surface(f'C5-{n}-{family}-{seed}', p, tri, uniforms, radius,
                   origin, frame, dim, ids[perm])


@dataclass
class Draw:
    face: np.ndarray
    barycentric: np.ndarray
    points: np.ndarray
    mask: np.ndarray
