"""Reproducible n by n query problems for k=16.

No kernel is imported here. A repeated *coordinate* is not a repeated
point ID. Queries are independent of references except for explicit probes.
"""
import numpy as np

SIZES = (1024, 16384, 131072)
K = 16

def make_case(n, family, seed):
    if n < 64:
        raise ValueError("the generated problem needs at least 64 rows")
    r = np.random.default_rng(np.random.SeedSequence([seed, n, 101]))
    if family == "regular":
        return r.uniform(-1.0, 1.0, (n, 3)), r.uniform(-1.0, 1.0, (n, 3))
    if family != "hard":
        raise ValueError(f"bad family {family!r}")
    # Quantised, anisotropic point cloud with many exact, shared coordinates.
    # Integer scales keep ties exact in float64, even for distant probes.
    u = n * 3 // 4
    pts = r.integers(-256, 257, size=(u, 3))
    pts[:, 2] //= 32
    pts[:, 0] += 768
    points = np.vstack([pts, pts[r.integers(u, size=n-u)]])
    queries = r.integers(-256, 257, size=(n, 3))
    queries[:, 2] //= 32
    queries[:, 0] += 768
    # Six distinct locations on a sphere, repeated four times, and
    # 24 coincident points at a second isolated location.
    shell = np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
    points[:24] = np.repeat(shell, 4, axis=0)
    points[24:48] = (-128, 0, 0)
    queries[0] = (0, 0, 0)
    queries[1] = (-128, 0, 0)
    queries[2:5] = np.eye(3, dtype=int) * (1 << 20)
    queries[5:8] = -queries[2:5]
    queries[8:n//8] = points[r.integers(n, size=n//8-8)]
    r.shuffle(points, axis=0)
    return np.ascontiguousarray(points / 256.), np.ascontiguousarray(queries / 256.)
