"""Fixed-corner observations of normalized sums of oriented area vectors."""

import numpy as np

import taichi_forge as ti

from .hinge import OK, face
from .._core.storage import _field
from .tri3 import _check


@ti.func
def unit_action(n, inverse_length, d):
    # The Jacobian of normalization is symmetric.
    return (d - n.dot(d) * n) * inverse_length


@ti.data_oriented
class NormalObservation:
    """One slot per physical vertex or per caller-supplied smoothing group.

    Slot and weight arrays use compact face order. The stored edge vectors
    bind every transpose to the last forward pose, even after x is edited.
    """

    def __init__(self, surface, slots=None, weights=None):
        self.surface = surface
        self.n = surface._vertex_count
        ids = surface.vertices.to_numpy()
        if surface._mapped:
            ids = surface._map.to_numpy()[ids]
        if slots is None:
            slots = ids
            self.count = self.n
        else:
            slots = np.asarray(slots)
            if slots.shape != ids.shape or slots.dtype.kind not in "iu" or slots.min() < 0 or slots.max() >= ids.size:
                raise ValueError("invalid corner slots")
            self.count = int(slots.max()) + 1
            owner = np.full(self.count, -1, "i")
            owner[slots] = ids
            if np.any(owner < 0) or not np.array_equal(owner[slots], ids):
                raise ValueError("each dense slot must name one physical node")
        weights = np.ones(ids.shape, "f") if weights is None else np.asarray(weights, "f")
        if weights.shape != ids.shape or not np.isfinite(weights).all() or weights.min() < 0:
            raise ValueError("expected finite nonnegative corner weights")
        self.slots = _field(slots)
        self.weight = ti.Vector.field(3, ti.f32, shape=surface.count)
        self.weight.from_numpy(np.ascontiguousarray(weights))
        self.e, self.f = [ti.Vector.field(3, ti.f32, shape=surface.count) for _ in range(2)]
        self.normal, self.tangent = [ti.Vector.field(3, ti.f32, shape=self.count) for _ in range(2)]
        self.scale = ti.field(ti.f32, shape=self.count)
        self.invalid = ti.field(ti.i32, shape=self.count)
        self.ready = False

    @ti.kernel
    def _forward(self, x: ti.template(), dx: ti.template()):
        for i in self.normal:
            self.normal[i] = ti.math.vec3(0.0)
            self.tangent[i] = ti.math.vec3(0.0)
            self.scale[i], self.invalid[i] = 0.0, 0
        for j in self.e:
            a, b, c = self.surface.indices(j)
            e, f = x[b] - x[a], x[c] - x[a]
            self.e[j], self.f[j] = e, f
            m = face(x[a], x[b], x[c])
            raw = e.cross(f)
            dr = (dx[b] - dx[a]).cross(f) + e.cross(dx[c] - dx[a])
            for k in ti.static(range(3)):
                i, w = self.slots[j][k], self.weight[j][k]
                if w > 0.0:
                    if m.status != OK:
                        ti.atomic_max(self.invalid[i], 1)
                    else:
                        self.normal[i] += w * raw
                        self.tangent[i] += w * dr
                        self.scale[i] += 2.0 * w * m.area
        for i in self.normal:
            size = self.normal[i].norm()
            if not self.invalid[i] and 2.0**-18 * self.scale[i] < size < ti.math.inf:
                n = self.normal[i] / size
                self.normal[i] = n
                self.scale[i] = 1.0 / size
                self.tangent[i] = unit_action(n, 1.0 / size, self.tangent[i])
            else:
                self.normal[i] = ti.math.vec3(0.0)
                self.tangent[i] = ti.math.vec3(0.0)
                self.invalid[i], self.scale[i] = 1, 0.0

    def forward(self, x, dx):
        _check(x, self.n)
        _check(dx, self.n)
        if any(v is w for v in (x, dx) for w in (self.normal, self.tangent, self.e, self.f, self.weight)):
            raise ValueError("aliased inputs")
        self.ready = False
        self._forward(x, dx)
        self.ready = True

    @ti.kernel
    def _transpose(self, seed: ti.template(), out: ti.template()):
        for j in self.e:
            s = ti.math.vec3(0.0)
            for k in ti.static(range(3)):
                i = self.slots[j][k]
                if self.invalid[i] == 0:
                    s += self.weight[j][k] * unit_action(self.normal[i], self.scale[i], seed[i])
            a, b, c = self.surface.indices(j)
            left = self.f[j].cross(s)
            right = s.cross(self.e[j])
            out[a] -= left + right
            out[b] += left
            out[c] += right

    def transpose(self, seed, out):
        if not self.ready:
            raise ValueError("forward required")
        _check(seed, self.count)
        _check(out, self.n)
        if any(out is v for v in (seed, self.normal, self.tangent, self.e, self.f, self.weight)):
            raise ValueError("aliased output")
        self._transpose(seed, out)
