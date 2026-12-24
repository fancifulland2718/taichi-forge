from dataclasses import dataclass
from hashlib import sha256
import numpy as np


@dataclass(frozen=True)
class Cloud:
    name: str
    points: np.ndarray
    origin: np.ndarray
    step: np.ndarray

    def digest(self):
        h = sha256()
        for x in (self.points, self.origin, self.step):
            h.update(x.dtype.str.encode())
            h.update(str(x.shape).encode())
            h.update(np.ascontiguousarray(x).view(np.uint8))
        return h.hexdigest()


@dataclass
class Cells:
    keys: np.ndarray
    counts: np.ndarray
    inverse: np.ndarray
    offsets: np.ndarray
    members: np.ndarray
    centroids: np.ndarray


def generate(n=4096, family='regular', seed=17):
    if family not in ('regular', 'hard') or n < 256:
        raise ValueError('invalid cloud')
    rng = np.random.default_rng(seed)
    if family == 'regular':
        # A finite box containing several points per occupied cell on average.
        m = max(4, int((n/3.)**(1./3.)))
        step = rng.uniform(.07, .34, 3)
        origin = rng.uniform(-.85, .85, 3)
        x = rng.uniform(-.58*m, .42*m, (n, 3))
        p = origin + x*step
    else:
        # Holes, duplicate runs, narrow boundaries and offsets beyond i32.
        step = np.array([.125, .1, 1./3.])[rng.permutation(3)]
        origin = np.array([.0625, -.375, .25])
        x = rng.uniform(-128., 128., (n, 3))
        b = n//8
        huge = np.array([-(2**42)+9., (2**39)+3., -(2**36)+5.])
        x[:2*b] = huge + rng.uniform(.08, .92, (2*b,3))
        # Identical low words force a hash that discards high bits to collide.
        x[2*b:3*b] = (np.arange(b)[:,None] % 4096)*(2**32) + np.array([.3,.4,.7])
        x[3*b:4*b] = x[2*b:3*b]
        p = x*step + origin
        k = rng.integers(-96, 97, (b, 3))
        # Keep boundary fixtures at nonzero world coordinates. Subnormal
        # values at zero are covered separately by an integer-bit oracle.
        y = k*step + origin
        y[y == 0.] = .25
        p[4*b:5*b] = np.nextafter(y, -np.inf)
        p[5*b:6*b] = y
        p[6*b:7*b] = np.nextafter(y, np.inf)
        p = p[rng.permutation(n)]
    return Cloud(f'G8-{n}-{family}-{seed}', np.ascontiguousarray(p), origin, step)
