"""Local surface stretches and the fixed-layout Tri3 view."""

import taichi_forge as ti

from .._core.compensated import _cross_parts, _split
from .._core.storage import _vector_table
from .._core.support import scatter_add

_Metric = ti.types.struct(area=ti.f32, normal=ti.math.vec3, tangent=ti.math.vec3, g1=ti.math.vec3, g2=ti.math.vec3)


@ti.func
def _area_normal(e, f):
    raw = e.cross(f)
    twice = raw.norm()
    normal = ti.math.vec3(0.0)
    if 0.0 < twice < ti.math.inf:
        normal = raw / twice
    return twice, normal


@ti.func
def _metric(e, f):
    # First edge defines the material x axis. No Gram determinant subtraction.
    zero = ti.math.vec3(0.0)
    m = _Metric(area=0.0, normal=zero, tangent=zero, g1=zero, g2=zero)
    twice, n = _area_normal(e, f)
    length = e.norm()
    if 0.0 < length < ti.math.inf and 0.0 < twice < ti.math.inf:
        g1, g2 = f.cross(n) / twice, n.cross(e) / twice
        if (ti.abs(g1) < ti.math.inf).all() and (ti.abs(g2) < ti.math.inf).all():
            m = _Metric(area=twice * 0.5, normal=n, tangent=e / length, g1=g1, g2=g2)
    return m


@ti.func
def _matrix(a, b, g, h):
    return a.outer_product(g) + b.outer_product(h)


@ti.func
def principal_stretches(F):
    """Singular values of a local 3x2 f32 surface deformation gradient.

    gram = F^T F, half_gap = (maximum^2 - minimum^2) / 2. The normal
    follows the column order. Require positive computed area and a finite,
    representable Gram spectrum. Ignore the other fields unless valid.
    Equal stretches are valid and do not select a principal direction.
    """
    ti.static_assert(F.n == 3 and F.m == 2, "expected a 3x2 deformation gradient")
    a, b = F[:, 0], F[:, 1]
    gram = F.transpose() @ F
    mean = 0.5 * gram[0, 0] + 0.5 * gram[1, 1]
    lo, hi, gap = 0.0, 0.0, 0.0
    normal = ti.math.vec3(0)
    valid = False
    if 0.0 < mean < ti.math.inf:
        # Scale before squaring to avoid fourth powers of the input scale.
        deviator = ti.Vector([0.5 * (gram[0, 0] - gram[1, 1]), gram[0, 1]])
        gap = mean * (deviator / mean).norm()
        hi = ti.sqrt(mean + gap)
        # sigma_min * sigma_max = area, even when mean - gap rounds to zero.
        # Split products only on thin triangles with cancelling minors.
        cross = a.cross(b)
        if ti.abs(cross).max() < mean * (1.0 / 256.0):
            ah, al = _split(a)
            bh, bl = _split(b)
            cross = _cross_parts(ah, al, bh, bl)
        scaled = cross / mean
        area = scaled.norm()
        if 0.0 < area < ti.math.inf and 0.0 < hi < ti.math.inf:
            normal = scaled / area
            # Rounding the area ratio separately can split a repeated root.
            lo = hi if gap == 0.0 else ti.min(hi, area * (mean / hi))
            valid = lo > 0.0
    return ti.Struct(minimum=lo, maximum=hi, gram=gram, half_gap=gap, normal=normal, valid=valid)


def _check(x, n):
    _vector_table(x)
    if not isinstance(x, ti.Field) or x.shape != (n,):
        raise ValueError("expected a flat physical vec3f Field")


@ti.data_oriented
class Tri3:
    """One reference snapshot and one current snapshot per compact mesh face.

    Rebuild this view for a different surface or mapping. Call rebase for
    reference edits, update after position writes, and project after either
    before consuming display data. Use projection for checked host access.
    Previously acquired field references and the raw value, mass and out
    attributes remain reusable buffers. Differential operators run inside kernels.
    """

    def __init__(self, surface, rest, x):
        self.surface = surface
        self.n, self.m = surface._vertex_count, surface.count
        _check(rest, self.n)
        _check(x, self.n)
        self.reference = _Metric.field(shape=self.m)
        self.current = _Metric.field(shape=self.m)
        self.F = ti.Matrix.field(3, 2, ti.f32, shape=self.m)
        self.stretch = ti.Vector.field(2, ti.f32, shape=self.m)
        self.value = ti.field(ti.f32, shape=self.n)
        self.mass = ti.field(ti.f32, shape=self.n)
        self.out = ti.Vector.field(3, ti.f32, shape=self.n)
        self.rebase(rest, x)

    @ti.func
    def _edges(self, i, x: ti.template()):
        ids = self.surface.indices(i)
        return x[ids.y] - x[ids.x], x[ids.z] - x[ids.x]

    @ti.kernel
    def _prepare(self, rest: ti.template()):
        for i in range(self.m):
            e, f = self._edges(i, rest)
            self.reference[i] = _metric(e, f)

    @ti.kernel
    def _update(self, x: ti.template()):
        for i in range(self.m):
            e, f = self._edges(i, x)
            r = self.reference[i]
            c = _metric(e, f)
            self.current[i] = c
            a, b = ti.math.vec3(0.0), ti.math.vec3(0.0)
            if r.area > 0 and c.area > 0:
                t = r.tangent
                u = r.normal.cross(t)
                a = e * r.g1.dot(t) + f * r.g2.dot(t)
                b = e * r.g1.dot(u) + f * r.g2.dot(u)
            deformation = ti.Matrix.cols([a, b])
            self.F[i] = deformation
            s = principal_stretches(deformation)
            self.stretch[i] = ti.Vector([s.maximum, s.minimum])

    @property
    def projection_current(self):
        """Whether project ran since the latest update or rebase.

        This host-side flag does not track external edits to borrowed fields.
        """
        return self._projection_current

    @property
    def projection(self):
        """Return the current value, mass and normal fields without copying."""
        if not self._projection_current:
            raise RuntimeError("Call project() after the latest update() or rebase()")
        return self.value, self.mass, self.out

    def rebase(self, rest, x):
        _check(rest, self.n)
        _check(x, self.n)
        self._projection_current = False
        self._prepare(rest)
        self._update(x)

    def update(self, x):
        _check(x, self.n)
        self._projection_current = False
        self._update(x)

    @ti.func
    def valid(self, i):
        return self.reference[i].area > 0 and self.current[i].area > 0

    @ti.func
    def _get(self, i, reference: ti.template()):
        if ti.static(reference):
            return self.reference[i]
        else:
            return self.current[i]

    @ti.func
    def gradient(self, i, field: ti.template(), reference: ti.template() = False):
        """Ambient tangent vector. Subtract the anchor to preserve constants."""
        g = self._get(i, reference)
        y = ti.math.vec3(0.0)
        if self.valid(i):
            a, b = self._edges(i, field)
            y = a * g.g1 + b * g.g2
        return y

    @ti.func
    def jacobian(self, i, field: ti.template(), reference: ti.template() = False):
        """Rows are the three component gradients in ambient coordinates."""
        g = self._get(i, reference)
        y = ti.Matrix.zero(ti.f32, 3, 3)
        if self.valid(i):
            a, b = self._edges(i, field)
            y = _matrix(a, b, g.g1, g.g2)
        return y

    @ti.func
    def add_transpose(self, i, flux, dst: ti.template(), reference: ti.template() = False):
        """Add G^T A flux. Vector flux for scalar fields, matrix for vec3."""
        if self.valid(i):
            g = self._get(i, reference)
            ids = self.surface.indices(i)
            b = g.area * (flux @ g.g1)
            c = g.area * (flux @ g.g2)
            # Combine gradients before contracting. Two rounded fluxes can
            # cancel an entire small stiffness coefficient on thin triangles.
            dst[ids.x] -= g.area * (flux @ (g.g1 + g.g2))
            dst[ids.y] += b
            dst[ids.z] += c

    @ti.kernel
    def _project(self, values: ti.template(), mask: ti.template(), mode: ti.i32):
        for i in range(self.n):
            self.out[i] = ti.math.vec3(0.0)
            self.mass[i], self.value[i] = 0.0, 0.0
        for i in range(self.m):
            if self.valid(i):
                ids = self.surface.indices(i)
                c = self.current[i]
                # Geometric normals are independent of result-field validity.
                scatter_add(ids, ti.math.vec3(c.area), c.normal, self.out)
                if mask[i]:
                    weight = 1.0
                    if mode == 1:
                        weight = self.reference[i].area / 3.0
                    elif mode == 2:
                        weight = c.area / 3.0
                    for k in ti.static(range(3)):
                        self.mass[ids[k]] += weight
                        self.value[ids[k]] += weight * values[i]
        for i in range(self.n):
            length = self.out[i].norm()
            if length > 0.0:
                self.out[i] = self.out[i] / length
            if self.mass[i] > 0.0:
                self.value[i] /= self.mass[i]

    def project(self, values, mask, mode="equal"):
        """Input rows are compact face rows. Zero mass marks unsupported nodes."""
        modes = {"equal": 0, "reference": 1, "current": 2}
        if mode not in modes:
            raise ValueError("expected equal, reference or current")
        for a, dtype in ((values, ti.f32), (mask, ti.i32)):
            if (
                not isinstance(a, ti.Field)
                or isinstance(a, ti.MatrixField)
                or a.dtype != dtype
                or a.shape != (self.m,)
                or any(a.snode.ptr.offset)
            ):
                raise ValueError("expected matching scalar face Fields")
            if a is self.mass or a is self.value:
                raise ValueError("aliased projection")
        self._projection_current = False
        self._project(values, mask, modes[mode])
        self._projection_current = True
