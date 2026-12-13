"""Independent f64 SAT and exhaustive Euclidean features for small clearance audits.

Swept caps and extruded edges cover the boundary of a translated convex
polytope. Redundant internal triangles stay inside the swept set. For a
nonconvex target, surface=True checks crossing of individual triangles
and assumes an initially exterior stroke (no containment classification).
"""

import numpy as np


def _edges(t):
    return np.unique(np.sort(np.vstack([t[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0)


def _axes(a):
    x = a.reshape(-1, 3)
    norms = np.linalg.norm(x, axis=1)
    return x[norms > 0] / norms[norms > 0, None]


def _normals(a):
    return np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])


def _gap(x, y, d):
    a, b = x @ d.T, y @ d.T
    return np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)).max(initial=-np.inf)


def _surface_intersection(x, t, edges, tri):
    # Separating axes between a full-dimensional convex body and a triangle.
    d = _axes(_normals(x[t]))
    f = x @ d.T
    r = tri @ d.T
    candidates = np.all((r.min(1) <= f.max(0)) & (r.max(1) >= f.min(0)), axis=1)
    for abc in tri[candidates]:
        e = np.roll(abc, -1, axis=0) - abc
        axes = _axes(np.vstack([np.cross(e[0], e[1]), np.cross(edges[:, None, :], e).reshape(-1, 3)]))
        if _gap(x, abc, axes) <= 0:
            return True
    return False


def _vertices(points, tri):
    normal = _normals(tri)
    norm = np.linalg.norm(normal, axis=1)
    keep = norm > 0
    a = tri[keep]
    n = normal[keep] / norm[keep, None]
    interior = np.ones((len(points), len(a)), bool)
    best = np.inf
    for i in range(3):
        v = a[:, i]
        e = a[:, (i + 1) % 3] - v
        r = points[:, None, :] - v
        interior &= (r * np.cross(n, e)).sum(2) >= 0
        s = np.clip((r * e).sum(2) / (e * e).sum(1), 0.0, 1.0)
        best = min(best, np.linalg.norm(r - s[:, :, None] * e, axis=2).min())
    return min(best, abs((r * n).sum(2))[interior].min(initial=np.inf))


def _lines(a, b, e, f):
    # Closed segment endpoints were covered by the vertex tests.
    n = np.cross(e[:, None, :], f)
    den = (n * n).sum(2)
    r = b - a[:, None, :]
    u = (np.cross(r, f) * n).sum(2)
    v = (np.cross(r, e[:, None, :]) * n).sum(2)
    valid = (u > 0) & (v > 0) & (u < den) & (v < den)
    return (abs((r * n).sum(2)[valid]) / np.sqrt(den[valid])).min(initial=np.inf)


def distance(a, b, pose_a, pose_b, v, *, surface=False):
    x = a.vertices.astype(float) @ pose_a[:, :3].T + (pose_a[:, 3].astype(float) - pose_b[:, 3])
    y = b.vertices.astype(float) @ pose_b[:, :3].T
    t, s = a.triangles, b.triangles
    if np.any(v):
        n = len(x)
        i, j = _edges(t).T
        t = np.vstack([t, t + n, np.column_stack((i, j, j + n)), np.column_stack((i, j + n, i + n))])
        x = np.vstack((x, x + v))
    a0, a1 = x[_edges(t)].transpose(1, 0, 2)
    b0, b1 = y[_edges(s)].transpose(1, 0, 2)
    e, f = a1 - a0, b1 - b0
    if surface:
        if _surface_intersection(x, t, e, y[s]):
            return 0.0
    else:
        d = _axes(np.vstack([_normals(x[t]), _normals(y[s]), np.cross(e[:, None, :], f).reshape(-1, 3)]))
        if _gap(x, y, d) <= 0:
            return 0.0
    return min(_vertices(x, y[s]), _vertices(y, x[t]), _lines(a0, b0, e, f))
