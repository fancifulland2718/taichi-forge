"""Independent f64 NumPy inverse CDF and SciPy conflict graph."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.stats import chi2
from .inputs import generate, Draw




def measures(v, f):
    p = v[f]
    return .5 * np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)


def greedy(points, radius):
    # Undirected pair list, then lower original index owns a conflict. Strict
    # inequality permits retaining points that are exactly radius apart.
    tree = cKDTree(points)
    edges = tree.query_pairs(radius*(1.+1.e-12), output_type='ndarray')
    delta = points[edges[:, 1]] - points[edges[:, 0]]
    edges = edges[np.einsum('ij,ij->i', delta, delta) < radius*radius]
    n = len(points)
    upper = csr_matrix((np.ones(len(edges), dtype='u1'), (edges[:, 0], edges[:, 1])),
                       shape=(n, n))
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if keep[i]:
            keep[upper.indices[upper.indptr[i]:upper.indptr[i+1]]] = False
    return keep


class NumpySampler:
    def __init__(self, m):
        self.m = m
        self.area = measures(m.vertices, m.faces)
        self.cdf = np.cumsum(self.area)
        if not (self.cdf[-1] > 0 and np.isfinite(self.cdf[-1])):
            raise ValueError('no surface measure')

    def solve(self):
        x, y, z = self.m.uniforms.T
        t = np.minimum(x * self.cdf[-1], np.nextafter(self.cdf[-1], -np.inf))
        face = np.searchsorted(self.cdf, t, side='right')
        root = np.sqrt(y)
        bary = np.column_stack((1.-root, root*(1.-z), root*z))
        points = np.einsum('ij,ijk->ik', bary, self.m.vertices[self.m.faces[face]])
        return Draw(face, bary, points, greedy(points, self.m.radius))


def low_band(uv, band=5):
    # Exact low-order Fourier modes on the known rectangle; exclude DC
    # and conjugate duplicates. Dividing by N puts i.i.d. mean power at one.
    x = np.arange(band+1)
    y = np.arange(-band, band+1)
    cut = ((x[:, None]**2 + y[None, :]**2 <= band**2) &
           ((x[:, None] > 0) | (y[None, :] > 0)))
    ex = np.exp((-2j*np.pi) * x[:, None] * uv[None, :, 0])
    ey = np.exp((-2j*np.pi) * uv[:, 1:2] * y[None, :])
    return float(np.mean(np.abs((ex @ ey)[cut])**2) / len(uv))


def dispersion(m, d, area):
    n = len(d.face)
    p = area / area.sum()
    expected = n*p
    # Group successive triangle IDs until the expected count is at least
    # eight. This keeps tiny sliver panels in the test without tiny bins.
    bins = np.zeros(len(area), np.int32)
    running = 0.
    group = 0
    for i in range(len(area)):
        bins[i] = group
        running += expected[i]
        if running >= 8.:
            group += 1
            running = 0.
    if running < 8. and group > 0:
        bins[bins == group] = group-1
    e = np.bincount(bins, weights=expected)
    o = np.bincount(bins[d.face], minlength=len(e))
    chi = float(np.sum((o-e)**2/e))
    bary = d.barycentric
    first_z = np.max(np.abs(bary.mean(axis=0)-1./3.)) / np.sqrt(1./(18.*n))
    second_z = (np.max(np.abs(np.mean(bary*bary, axis=0)-1./6.)) /
                np.sqrt((1./15.-1./36.)/n))
    uv = m.uv(d.points)
    uvk = uv[d.mask]
    base = low_band(uv)
    low = low_band(uvk)
    k = int(d.mask.sum())
    shuffled = np.random.default_rng(101).choice(n, k, replace=False)
    matched = low_band(uv[shuffled])
    layers = m.layer_id[d.face]
    q = float((area @ m.layer_id) / area.sum())
    return dict(area_groups=len(e), min_expected=float(e.min()), chi2_stat=chi,
                chi2_p=float(chi2.sf(chi, len(e)-1)),
                bary_mean_max_z=float(first_z), bary_square_max_z=float(second_z),
                expected_second_layer=q, observed_second_layer=float(layers.mean()),
                retained_second_layer=float(layers[d.mask].mean()),
                zero_area_selected=int((area[d.face] <= 0).sum()),
                low_power_input=base, low_power_kept=low, low_power_random_same_n=matched,
                low_power_ratio=low/matched)


def separation(d, radius):
    kept = d.points[d.mask]
    tree = cKDTree(kept)
    dist, _ = tree.query(d.points, k=2, workers=1)
    nearest = float(dist[d.mask, 1].min())
    blocked = float(dist[~d.mask, 0].max(initial=0.))
    # Verify that a rejected candidate could have been excluded when visited.
    # Nearest is not necessarily the first blocker, so check all earlier
    # retained neighbours with a separate sparse distance matrix.
    kept_ids = np.flatnonzero(d.mask)
    dropped = np.flatnonzero(~d.mask)
    matrix = tree.sparse_distance_matrix(cKDTree(d.points[dropped]),
                                         radius*(1.+1.e-12), output_type='coo_matrix')
    valid = (kept_ids[matrix.row] < dropped[matrix.col]) & (matrix.data < radius)
    covered = np.unique(matrix.col[valid]).size
    return dict(kept=len(kept), retained=len(kept)/len(d.mask),
                min_spacing=nearest, min_over_radius=nearest/radius,
                max_rejected_over_radius=blocked/radius,
                rejected_without_earlier_blocker=int(len(dropped)-covered))


if __name__ == '__main__':
    for fam in ('regular', 'hard'):
        m = generate(1024, fam)
        sampler = NumpySampler(m)
        d = sampler.solve()
        print(m.name, m.radius, dispersion(m, d, sampler.area), separation(d, m.radius))
