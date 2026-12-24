"""f64 heat method using Forge CPU finite elements and Jacobi-PCG.

The vectorized host work is limited to validation, selecting connected vertices,
allocating native buffers and expanding the distance vector. All graph traversal,
assembly, matrix applications, inner products and fluxes run in Forge.
"""
from dataclasses import dataclass
import numpy as np
import taichi_forge as ti

I = ti.types.ndarray(dtype=ti.i32, ndim=1)
I2 = ti.types.ndarray(dtype=ti.i32, ndim=2)
D = ti.types.ndarray(dtype=ti.f64, ndim=1)
D2 = ti.types.ndarray(dtype=ti.f64, ndim=2)
D3 = ti.types.ndarray(dtype=ti.f64, ndim=3)


@ti.func
def _root(parent: ti.template(), i):
    j = i
    while parent[j] != j:
        parent[j] = parent[parent[j]]
        j = parent[j]
    return j


@ti.kernel
def _component(f: I2, source: ti.i32, parent: I, rank: I, local: I):
    ti.loop_config(serialize=True)
    for i in range(parent.shape[0]):
        parent[i] = i
        rank[i] = 0
    ti.loop_config(serialize=True)
    for a in range(f.shape[0]):
        for j in ti.static(range(2)):
            p = _root(parent, f[a, 0])
            q = _root(parent, f[a, j + 1])
            if p != q:
                if rank[p] < rank[q]:
                    parent[p] = q
                else:
                    parent[q] = p
                    if rank[p] == rank[q]:
                        rank[p] += 1
    target = _root(parent, source)
    count = 0
    ti.loop_config(serialize=True)
    for i in range(parent.shape[0]):
        local[i] = -1
        if _root(parent, i) == target:
            local[i] = count
            count += 1


@ti.func
def _vec(v: ti.template(), i):
    return ti.Vector([v[i, 0], v[i, 1], v[i, 2]])


@ti.kernel
def _elements(v: D2, f: I2, area: D, gradients: D3, weights: D2):
    # Orientation-independent barycentric gradients in the local tangent
    # basis. K_ij = -cot(theta_opposite)/2 for i != j.
    for a in range(f.shape[0]):
        p0 = _vec(v, f[a, 0])
        u = _vec(v, f[a, 1]) - p0
        v2 = _vec(v, f[a, 2]) - p0
        aa, bb, ab = u.dot(u), v2.dot(v2), u.dot(v2)
        c = u.cross(v2)
        denom = c.dot(c)
        area[a] = 0.0
        if denom > 0.0:
            length = ti.sqrt(denom)
            area[a] = .5 * length
            g1 = (bb * u - ab * v2) / denom
            g2 = (aa * v2 - ab * u) / denom
            for k in ti.static(range(3)):
                gradients[a, 0, k] = -g1[k] - g2[k]
                gradients[a, 1, k] = g1[k]
                gradients[a, 2, k] = g2[k]
            weights[a, 0] = .5 * ab / length
            weights[a, 1] = .5 * (aa - ab) / length
            weights[a, 2] = .5 * (bb - ab) / length


@ti.kernel
def _graph(v: D2, f: I2, area: D, weights: D2, mass: D, diag: D,
           ptr: I, cursor: I, cols: I, values: D) -> ti.f64:
    # Each face contributes two candidate neighbours per incident vertex.
    # Compact in-place after merging duplicate edges in each unsorted row.
    n = mass.shape[0]
    ti.loop_config(serialize=True)
    for i in range(n):
        mass[i] = 0.
        ptr[i] = 0
    ti.loop_config(serialize=True)
    for a in range(f.shape[0]):
        for k in ti.static(range(3)):
            i = f[a, k]
            ptr[i] += 2
            mass[i] += area[a] / 3.
    head = 0
    ti.loop_config(serialize=True)
    for i in range(n):
        end = head + ptr[i]
        ptr[i] = head
        cursor[i] = head
        head = end
    ti.loop_config(serialize=True)
    for a in range(f.shape[0]):
        for k in range(3):
            i = f[a, k]
            for d in ti.static(range(1, 3)):
                j = f[a, (k + d) % 3]
                w = weights[a, (k + 3 - d) % 3]
                q = ptr[i]
                while q < cursor[i]:
                    if cols[q] == j:
                        break
                    q += 1
                if q == cursor[i]:
                    cols[q] = j
                    values[q] = w
                    cursor[i] = q + 1
                else:
                    values[q] += w
    m = 0
    length = 0.
    ti.loop_config(serialize=True)
    for i in range(n):
        begin = ptr[i]
        ptr[i] = m
        s = 0.
        for q in range(begin, cursor[i]):
            j = cols[q]
            w = values[q]
            cols[m], values[m] = j, w
            s += w
            m += 1
            length += (_vec(v, j) - _vec(v, i)).norm()
        diag[i] = s
    ptr[n] = m
    return (length / m)**2


@ti.kernel
def _divergence(heat: D, f: I2, area: D, grad: D3, b: D) -> ti.i32:
    for i in range(b.shape[0]):
        b[i] = 0.
    zeros = 0
    ti.loop_config(serialize=True)
    for a in range(f.shape[0]):
        x = ti.Vector.zero(ti.f64, 3)
        for j in ti.static(range(1, 3)):
            du = heat[f[a, 0]] - heat[f[a, j]]
            for k in ti.static(range(3)):
                x[k] += du * grad[a, j, k]
        scale = ti.max(ti.abs(x[0]), ti.abs(x[1]), ti.abs(x[2]))
        if scale > 0.:
            x /= scale
            x /= x.norm()
        else:
            zeros += 1
        for j in ti.static(range(3)):
            rhs = 0.
            for k in ti.static(range(3)):
                rhs += x[k] * grad[a, j, k]
            b[f[a, j]] += area[a] * rhs
    return zeros


@ti.kernel
def _pcg(csr: ti.template(), heat: ti.i32, t: ti.f64,
         source: ti.i32, iterations: ti.i32, rtol: ti.f64, tail_tol: ti.f64,
         f: I2, weights: D2, mass: D, diag: D, ptr: I, cols: I, values: D,
         b: D, x: D, r: D, p: D, ap: D, inv: D, details: D):
    # Entire solve stays inside a serial kernel. Heat is M+tK, Poisson is
    # the source-pinned free block of K. Zeroing p[source] enforces the pin.
    ti.loop_config(serialize=True)
    for _ in range(1):
        n = x.shape[0]
        rz = 0.
        scale2 = 0.
        mmin = mass[0]
        for i in range(n):
            x[i] = 0.
            rhs = b[i]
            mmin = ti.min(mmin, mass[i])
            if heat != 0:
                rhs = 1. if i == source else 0.
                inv[i] = 1. / (mass[i] + t * diag[i])
            else:
                if i == source:
                    rhs = 0.
                inv[i] = 1. / diag[i]
            r[i] = rhs
            p[i] = rhs * inv[i]
            rz += rhs * p[i]
            scale2 += rhs * rhs
        k = 0
        bad = 0
        res2 = scale2
        target = rtol * ti.sqrt(scale2)
        residual = ti.sqrt(res2)
        # r and p store the true recurrence vectors divided by shrink.
        # Scaling both by a power of two preserves alpha and beta exactly
        # while keeping their squared norms far from underflow.
        shrink = 1.
        rescales = 0
        while k < iterations and residual > target:
            if ti.static(csr):
                for i in range(n):
                    s = 0.
                    x0 = p[i]
                    for q in range(ptr[i], ptr[i + 1]):
                        s += values[q] * (x0 - p[cols[q]])
                    ap[i] = s
            else:
                for i in range(n):
                    ap[i] = 0.
                for a in range(f.shape[0]):
                    for j in ti.static(range(3)):
                        l = f[a, (j + 1) % 3]
                        h = f[a, (j + 2) % 3]
                        dv = weights[a, j] * (p[l] - p[h])
                        ap[l] += dv
                        ap[h] -= dv
            pap = 0.
            for i in range(n):
                if heat != 0:
                    ap[i] = t * ap[i] + mass[i] * p[i]
                elif i == source:
                    ap[i] = 0.
                pap += p[i] * ap[i]
            if not (pap > 0.):
                bad = 1
                break
            alpha = rz / pap
            old = rz
            rz, res2 = 0., 0.
            correction = alpha * shrink
            xmin = ti.abs(x[0] + correction * p[0])
            for i in range(n):
                xi = x[i] + correction * p[i]
                ri = r[i] - alpha * ap[i]
                x[i] = xi
                r[i] = ri
                rz += ri * ri * inv[i]
                res2 += ri * ri
                xmin = ti.min(xmin, ti.abs(xi))
            if heat != 0 and tail_tol > 0.:
                # Relative accuracy at the coldest vertex matters because the
                # next stage normalizes the gradient of this solution.
                target = ti.min(ti.sqrt(scale2) * rtol, mmin * xmin * tail_tol)
            residual = ti.sqrt(res2) * shrink
            beta = rz / old
            for i in range(n):
                p[i] = r[i] * inv[i] + beta * p[i]
            k += 1
            if heat != 0 and tail_tol > 0.:
                if target <= 0. and residual <= 0.:
                    bad = 3
                    break
                if res2 < 8.636168555094445e-78 and residual > target:
                    # Below 2^-256, rescale by 2^128. Seven such steps
                    # cover normal doubles; never trust flushed subnormals.
                    if rescales >= 7:
                        bad = 3
                        break
                    factor = 3.402823669209385e38
                    for i in range(n):
                        p[i] *= factor
                        r[i] *= factor
                    rz *= factor * factor
                    shrink /= factor
                    rescales += 1
        if residual > target and bad == 0:
            bad = 2
        details[0] = ti.cast(k, ti.f64)
        details[1] = residual
        details[2] = target
        details[3] = ti.cast(bad, ti.f64)
        details[4] = ti.cast(rescales, ti.f64)


@ti.kernel
def _row_error(x: D, mass: D, diag: D, ptr: I, cols: I, values: D,
               t: ti.f64, source: ti.i32) -> ti.f64:
    # Componentwise backward error detects zero tails despite a small global
    # residual. Reject nonpositive heat rather than normalizing invalid data.
    worst = 0.
    for i in range(x.shape[0]):
        load = 1. if i == source else 0.
        lhs = (mass[i] + t * diag[i]) * x[i]
        den = ti.abs(lhs) + load
        for q in range(ptr[i], ptr[i+1]):
            c = t * values[q] * x[cols[q]]
            lhs -= c
            den += ti.abs(c)
        err = 1.
        if x[i] > 0. and den > 0.:
            err = ti.abs(lhs - load) / den
            if not (err >= 0.):
                err = 1.
        ti.atomic_max(worst, err)
    return worst


def _integers(n):
    return np.empty(n, np.int32)


def _reals(n):
    return np.empty(n, np.float64)


def select(vertices, faces, source):
    v = np.ascontiguousarray(vertices, np.float64)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError('vertices must be finite N x 3')
    if (f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer)
            or len(f) == 0 or f.min() < 0 or f.max() >= len(v)
            or len(f) * 6 >= 2**31 or len(v) >= 2**31):
        raise ValueError('faces must contain valid indices')
    if not isinstance(source, (int, np.integer)) or not 0 <= source < len(v):
        raise ValueError('invalid source')
    f = np.ascontiguousarray(f, np.int32)
    local = _integers(len(v))
    _component(f, source, _integers(len(v)), _integers(len(v)), local)
    keep = local >= 0
    if keep.sum() < 3:
        raise ValueError('source is isolated')
    if keep.all():
        return v, f, int(source), keep
    return v[keep], local[f[keep[f[:, 0]]]], int(local[source]), keep


@dataclass
class Heat:
    vertices: np.ndarray
    faces: np.ndarray
    source: int
    mode: str = 'csr'
    rtol: float = 1.e-12
    tail_tol: float = 1.e-10
    max_steps: int = 6000

    def __post_init__(self):
        if self.mode not in ('element', 'csr'):
            raise ValueError('unknown solver')
        if not (0. < self.rtol < 1. and 0. <= self.tail_tol < 1. and self.max_steps > 0):
            raise ValueError('invalid stopping criteria')
        v, f, s, self.keep = select(self.vertices, self.faces, self.source)
        self.v, self.f, self.s = v, f, s
        n, m = len(v), len(f)
        self.area = _reals(m)
        self.grad = _reals((m, 3, 3))
        self.weights = _reals((m, 3))
        _elements(v, f, self.area, self.grad, self.weights)
        if not np.all(np.isfinite(self.area) & (self.area > 0.)):
            raise ValueError('degenerate triangle')
        self.mass, self.diag = _reals(n), _reals(n)
        self.ptr, self.cols, self.values = _integers(n+1), _integers(6*m), _reals(6*m)
        self.t = _graph(v, f, self.area, self.weights, self.mass, self.diag,
                        self.ptr, _integers(n), self.cols, self.values)
        if not (self.t > 0 and np.all(self.diag > 0.) and np.isfinite(self.diag).all()):
            raise ValueError('invalid stiffness')
        self.b = np.zeros(n)
        self.heat, self.phi = _reals(n), _reals(n)
        self.work = [_reals(n) for _ in range(4)]
        self.stats = {}

    def _iterate(self, is_heat, x, source):
        details = _reals(5)
        _pcg(self.mode == 'csr', is_heat, self.t, source, self.max_steps,
             self.rtol, self.tail_tol, self.f, self.weights, self.mass, self.diag,
             self.ptr, self.cols, self.values, self.b, x, *self.work, details)
        self.stats['heat' if is_heat else 'poisson'] = {
            'steps': int(details[0]), 'recurrence_l2': details[1], 'target_l2': details[2],
            'error': int(details[3]), 'rescales': int(details[4])}
        if details[3] == 3:
            raise ArithmeticError(f'CG failed: f64 heat dynamic range exceeded {details}')
        if details[3] or not np.isfinite(details).all() or not np.isfinite(x).all():
            raise ArithmeticError(f'CG failed {details}')

    def solve(self, local_source=None):
        s = self.s if local_source is None else local_source
        if not 0 <= s < len(self.v):
            raise ValueError('source outside selected component')
        self._iterate(1, self.heat, s)
        eta = _row_error(self.heat, self.mass, self.diag, self.ptr, self.cols,
                         self.values, self.t, s)
        self.stats['heat']['max_row_error'] = eta
        if self.tail_tol > 0. and not (eta <= 1.e-8):
            raise ArithmeticError(f'invalid heat field, worst row error {eta}')
        self.stats['zero_faces'] = _divergence(self.heat, self.f, self.area, self.grad, self.b)
        self._iterate(0, self.phi, s)
        out = np.full(len(self.keep), np.inf)
        out[self.keep] = self.phi
        return out, self.heat
