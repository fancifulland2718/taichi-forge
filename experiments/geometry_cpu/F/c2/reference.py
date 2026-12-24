"""Independent f64 reference using per-face basis gradients and sparse LU."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components

if __package__:
    from .inputs import generate
else:
    from inputs import generate


def component(vertices, faces, source):
    n = len(vertices)
    one = np.ones(3 * len(faces), np.int8)
    graph = sp.csr_matrix((one, (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
                          shape=(n, n))
    _, ids = connected_components(graph, directed=False)
    keep = ids == ids[source]
    local = np.full(n, -1, np.int32)
    local[keep] = np.arange(keep.sum())
    return vertices[keep], local[faces[keep[faces[:, 0]]]], int(local[source]), keep


def edge_time(v, f):
    a = np.column_stack((f.ravel(), f[:, [1, 2, 0]].ravel()))
    a.sort(axis=1)
    a = np.unique(a, axis=0)
    return float(np.mean(np.linalg.norm(v[a[:, 0]] - v[a[:, 1]], axis=1))**2)


def local_geometry(v, f):
    # N x (p2-p1)/|N|^2 gives grad(phi0); alternatively derived by Green's theorem.
    p = v[f]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    aa = np.linalg.norm(normal, axis=1)
    if np.any(aa <= 0):
        raise ValueError('degenerate triangle')
    grads = np.cross(normal[:, None, :], p[:, [2, 0, 1]] - p[:, [1, 2, 0]])
    grads /= (aa**2)[:, None, None]
    area = aa * .5
    return area, grads


def field(u, f, grad):
    # Subtract one corner before evaluating to remove constant offsets.
    x = np.einsum('fij,fi->fj', grad, u[f[:, :1]] - u[f])
    norm = np.linalg.norm(x, axis=1)
    x[norm > 0] /= norm[norm > 0, None]
    return x


def flux(x, grad, area, f, n):
    b = np.einsum('fij,fj,f->fi', grad, x, area)
    return np.bincount(f.ravel(), weights=b.ravel(), minlength=n)


def metrics(values, exact):
    keep = np.isfinite(exact)
    v = values[keep]
    e = exact[keep]
    diff = np.abs(v - e)
    scale = e.max()
    return dict(max_over_radius=float(diff.max() / scale),
                rms_over_radius=float(np.linalg.norm(diff) / (scale * np.sqrt(len(e)))),
                mean_over_radius=float(diff.mean() / scale),
                min_value=float(v.min()), active=int(keep.sum()),
                unreachable=int((~keep).sum()),
                reachable_ok=bool(np.isfinite(v).all() and np.isposinf(values[~keep]).all()))


@dataclass
class Direct:
    mesh: object

    def __post_init__(self):
        m = self.mesh
        v, f, s, k = component(m.vertices, m.faces, m.source)
        self.v, self.f, self.source, self.keep = v, f, s, k
        self.area, self.grad = local_geometry(v, f)
        n, h = len(v), edge_time(v, f)
        self.t = h
        stiffness = np.einsum('fic,fjc,f->fij', self.grad, self.grad, self.area)
        idx = (np.repeat(f, 3, axis=1).ravel(), np.tile(f, (1, 3)).ravel())
        K = sp.coo_matrix((stiffness.ravel(), idx), shape=(n, n)).tocsc()
        mass = np.bincount(f.ravel(), np.repeat(self.area / 3., 3), minlength=n)
        self.heat = sp.diags(mass, format='csc') + self.t * K
        self.free = np.arange(n) != s
        self.K = K
        self.pin = K[self.free][:, self.free]
        self.lu_heat = splu(self.heat)
        self.lu_poisson = splu(self.pin)
        self.load = (np.arange(n) == s).astype(float)

    def solve(self):
        u = self.lu_heat.solve(self.load)
        b = self.rhs(u)
        phi = np.zeros_like(u)
        phi[self.free] = self.lu_poisson.solve(b[self.free])
        out = np.full(len(self.keep), np.inf)
        out[self.keep] = phi
        return out, u

    def rhs(self, u):
        return flux(field(u, self.f, self.grad), self.grad, self.area, self.f, len(self.v))

    def residuals(self, out, u):
        b = self.rhs(u)
        phi = out[self.keep]
        r = self.K @ phi - b
        ures = self.heat @ u - self.load
        norm = np.linalg.norm
        return dict(heat_l2=float(norm(ures)), poisson_rel=float(norm(r) / norm(b)),
                    poisson_free_rel=float(norm(r[self.free]) / norm(b[self.free])),
                    source=float(phi[self.source]), min_heat=float(u.min()),
                    max_heat=float(u.max()))


if __name__ == '__main__':
    for family in ('regular', 'hard'):
        m = generate(256, family, 17)
        solver = Direct(m)
        result, u = solver.solve()
        print(m.name, m.digest()[:12], metrics(result, m.exact), solver.residuals(result, u))
