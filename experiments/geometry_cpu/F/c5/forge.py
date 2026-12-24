"""Area transform and maximal hard-core subset using Forge CPU kernels."""
import numpy as np
import taichi_forge as ti
from .inputs import Draw

I = ti.types.ndarray(dtype=ti.i32, ndim=1)
I2 = ti.types.ndarray(dtype=ti.i32, ndim=2)
D = ti.types.ndarray(dtype=ti.f64, ndim=1)
D2 = ti.types.ndarray(dtype=ti.f64, ndim=2)


@ti.func
def _p(v: ti.template(), i):
    return ti.Vector([v[i, 0], v[i, 1], v[i, 2]])


@ti.kernel
def _areas(v: D2, f: I2, a: D):
    for i in range(f.shape[0]):
        p = _p(v, f[i, 0])
        b = _p(v, f[i, 1]) - p
        c = _p(v, f[i, 2]) - p
        a[i] = .5 * b.cross(c).norm()


@ti.kernel
def _prefix(a: D, cdf: D, bins: I) -> ti.i32:
    total = 0.
    last = -1
    ti.loop_config(serialize=True)
    for i in range(a.shape[0]):
        if a[i] > 0.:
            last = i
        total += a[i]
        cdf[i] = total
    k = 0
    ti.loop_config(serialize=True)
    for i in range(bins.shape[0]):
        boundary = total * (ti.cast(i, ti.f64) / bins.shape[0])
        while k < a.shape[0]-1 and cdf[k] <= boundary:
            k += 1
        bins[i] = k
    return last


@ti.kernel
def _draw(indexed: ti.template(), v: D2, f: I2, u: D2,
          cdf: D, bins: I, last: ti.i32, face: I, bary: D2, points: D2):
    for i in range(u.shape[0]):
        m = cdf.shape[0]
        target = u[i, 0] * cdf[m-1]
        k = last
        if target < cdf[m-1]:
            if ti.static(indexed):
                b = ti.min(bins.shape[0]-1, ti.cast(u[i, 0]*bins.shape[0], ti.i32))
                k = bins[b]
                # A bin boundary can round one ulp in either direction.
                while k > 0 and cdf[k-1] > target:
                    k -= 1
                while k < m-1 and cdf[k] <= target:
                    k += 1
            else:
                lo, hi = 0, m-1
                while lo < hi:
                    q = (lo+hi)//2
                    if cdf[q] <= target:
                        lo = q+1
                    else:
                        hi = q
                k = lo
        face[i] = k
        s = ti.sqrt(u[i, 1])
        a, b, c = 1.-s, s*(1.-u[i, 2]), s*u[i, 2]
        bary[i, 0], bary[i, 1], bary[i, 2] = a, b, c
        for j in ti.static(range(3)):
            points[i, j] = a*v[f[k, 0], j] + b*v[f[k, 1], j] + c*v[f[k, 2], j]


@ti.kernel
def _frame(v: D2, f: I2, main: ti.i32, oriented: ti.i32, axes: D2, bounds: D2):
    # A large non-degenerate face yields a stable orientation on flat patches.
    u = ti.Vector([1., 0., 0.])
    w = ti.Vector([0., 0., 1.])
    if oriented:
        p = _p(v, f[main, 0])
        d1 = _p(v, f[main, 1]) - p
        d2 = _p(v, f[main, 2]) - p
        u = d1.normalized()
        w = d1.cross(d2).normalized()
    b = w.cross(u).normalized()
    for k in ti.static(range(3)):
        axes[0, k], axes[1, k], axes[2, k] = u[k], b[k], w[k]
    lo = ti.Vector.zero(ti.f64, 3)
    hi = ti.Vector.zero(ti.f64, 3)
    ti.loop_config(serialize=True)
    for i in range(v.shape[0]):
        d = _p(v, i) - _p(v, 0)
        z = ti.Vector([d.dot(u), d.dot(b), d.dot(w)])
        lo = ti.min(lo, z)
        hi = ti.max(hi, z)
    for k in ti.static(range(3)):
        bounds[0, k] = lo[k]
        bounds[1, k] = hi[k]


@ti.func
def _hash(x, y, z, mask):
    # Unsigned wrap is part of the hash. Hash collisions only cost extra
    # exact distance checks; they cannot erase neighbours.
    i = ti.cast(x, ti.u32)*ti.u32(73856093)
    j = ti.cast(y, ti.u32)*ti.u32(19349663)
    k = ti.cast(z, ti.u32)*ti.u32(83492791)
    return ti.cast((i ^ j ^ k) & ti.cast(mask, ti.u32), ti.i32)


@ti.kernel
def _screen(dense: ti.template(), p: D2, origin: D, axes: D2, bounds: D2,
            inv_h: ti.f64, shape: I, shifts: I, r2: ti.f64,
            head: I, nxt: I, mask: I):
    for k in range(head.shape[0]):
        head[k] = -1
    ti.loop_config(serialize=True)
    for i in range(p.shape[0]):
        d = _p(p, i) - ti.Vector([origin[0], origin[1], origin[2]])
        cell = ti.Vector.zero(ti.i32, 3)
        for k in ti.static(range(3)):
            t = (d.dot(_p(axes, k)) - bounds[0, k]) * inv_h
            cell[k] = ti.max(1, ti.min(ti.cast(ti.floor(t), ti.i32)+1, shape[k]-2))
        x, y, z = cell[0], cell[1], cell[2]
        center = 0
        if ti.static(dense):
            center = x + shape[0]*(y + shape[1]*z)
        else:
            center = _hash(x, y, z, head.shape[0]-1)
        ok = 1
        q = 0
        while q < 27 and ok:
            addr = 0
            if ti.static(dense):
                addr = center + shifts[q]
            else:
                addr = _hash(x + q % 3 - 1, y + (q//3) % 3 - 1,
                             z + q//9 - 1, head.shape[0]-1)
            j = head[addr]
            while j >= 0 and ok:
                delta = _p(p, j) - _p(p, i)
                if delta.dot(delta) < r2:
                    ok = 0
                j = nxt[j]
            q += 1
        mask[i] = ok
        if ok:
            nxt[i] = head[center]
            head[center] = i


def _setup(m):
    v = np.ascontiguousarray(m.vertices, np.float64)
    f = np.asarray(m.faces)
    u = np.ascontiguousarray(m.uniforms, np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError('finite 3D vertices required')
    if (f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer)
            or len(f) == 0 or f.min() < 0 or f.max() >= len(v)):
        raise ValueError('invalid faces')
    if (u.ndim != 2 or u.shape[1] != 3 or len(u) == 0 or
            not np.isfinite(u).all() or u.min() < 0. or u.max() >= 1.):
        raise ValueError('random source must be N x 3 in [0,1)')
    if not np.isfinite(m.radius) or not m.radius > 0.:
        raise ValueError('invalid radius')
    if max(len(f), len(v), len(u)) >= 2**29:
        raise ValueError('index limit')
    return v, np.ascontiguousarray(f, np.int32), u


class Sampler:
    """Preprocess one surface and radius, then draw and thin the supplied stream."""
    def __init__(self, m, mode='adaptive', dense_limit=32):
        if mode not in ('hash', 'adaptive'):
            raise ValueError(mode)
        self.mode = mode
        v, f, u = _setup(m)
        self.v, self.f, self.u = v, f, u
        self.radius = m.radius
        n, nf = len(u), len(f)
        self.area = np.empty(nf)
        self.cdf = np.empty(nf)
        self.bins = np.empty(nf if mode == 'adaptive' else 1, np.int32)
        _areas(v, f, self.area)
        self.last = _prefix(self.area, self.cdf, self.bins)
        if not np.isfinite(self.cdf[-1]) or not self.cdf[-1] > 0.:
            raise ValueError('no surface measure')
        self.axes = np.empty((3, 3))
        self.bounds = np.empty((2, 3))
        _frame(v, f, int(self.area.argmax()), mode == 'adaptive', self.axes, self.bounds)
        extent = self.bounds[1]-self.bounds[0]
        eps = np.finfo(float).eps
        h = self.radius * (1.+128.*eps) + 128.*eps*float(extent.max())
        cells = np.floor(extent/h) + 3.
        if not np.isfinite(cells).all() or cells.max() > 2**29:
            raise ValueError('extent / radius outside grid limits')
        self.shape = cells.astype(np.int32)
        x, y, z = map(int, self.shape)
        self.inv_h = 1./h
        self.dense = bool(mode == 'adaptive' and x*y*z <= min(dense_limit*n, 2**26))
        if self.dense:
            self.slots = x*y*z
            self.shifts = np.array([a+x*(b+y*c) for c in (-1, 0, 1) for b in (-1, 0, 1)
                                    for a in (-1, 0, 1)], np.int32)
            self.route = 'dense'
        else:
            self.slots = 1 << (2*n-1).bit_length()
            self.shifts = np.zeros(1, np.int32)
            self.route = 'sparse-limit' if mode == 'adaptive' else 'sparse'

    def solve(self):
        n = len(self.u)
        face = np.empty(n, np.int32)
        bary = np.empty((n, 3))
        points = np.empty((n, 3))
        _draw(self.mode == 'adaptive', self.v, self.f, self.u, self.cdf,
              self.bins, self.last, face, bary, points)
        keep = np.empty(n, np.int32)
        _screen(self.dense, points, self.v[0], self.axes, self.bounds, self.inv_h, self.shape,
                self.shifts, self.radius**2, np.empty(self.slots, np.int32),
                np.empty(n, np.int32), keep)
        return Draw(face, bary, points, keep.astype(bool))
