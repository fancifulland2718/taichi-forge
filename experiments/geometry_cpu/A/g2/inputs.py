"""Seeded batches of independent 3D point sets. No hidden baseline calls."""
import numpy as np

WIDTH = 24
SIZES = (1, 64, 1024)


def rotations(rng, count):
    m = rng.normal(size=(count, 3, 3))
    q, r = np.linalg.qr(m)
    q *= np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None]
    q[:, :, 0] *= np.sign(np.linalg.det(q))[:, None]
    return q


def generate(size, family, seed, width=WIDTH):
    """One configuration, shape [size, width, 3] float64.

    Hard clouds have random orientation, a scale ratio from 1e6 to 1e10,
    and repeated points in random order. Coordinates are rounded to input
    binary64 *before* either solver sees them.
    """
    if family not in ('regular', 'hard') or width < 8:
        raise ValueError((family, width))
    rng = np.random.default_rng([2, size, width, int(family == 'hard'), seed])
    raw = rng.standard_normal((size, width, 3))
    if family == 'hard':
        raw[..., 2] *= 10.0 ** rng.uniform(-10, -6, (size, 1))
        ndup = width // 4
        raw[:, -ndup:] = raw[:, :ndup]
        raw = np.take_along_axis(raw, rng.uniform(size=(size, width, 1)).argsort(axis=1), axis=1)
    out = (raw @ rotations(rng, size)) * rng.uniform(0.25, 4, (size,1,1))
    return np.ascontiguousarray(out + rng.uniform(-8, 8, (size,1,3)), dtype=np.float64)


def pathological():
    """Additional exact-degeneracy probes. Status is explicit for rank < 3."""
    xy = np.array([[0.,0.,0.], [2,0,0], [2,2,0], [0,2,0]])
    cube = np.vstack((xy, xy+[0,0,2]))
    return {
        'single_point': (np.zeros_like(cube), 0),
        'line': (np.array([[i, 3*i, -i] for i in range(8)], np.float64), 1),
        'plane': (np.vstack((xy, xy)), 2),
        'cube': (cube, 3),
        'cube_center_edges': (np.vstack((cube, [[0,1,1],[1,1,1],[1,2,2],[2,2,2]])), 3),
        'tetra_dupes': (np.repeat(cube[[0,1,3,4]], 3, axis=0), 3),
    }
