"""Open display tube for one chain and world. No collision or end caps."""

from operator import index

import numpy as np

import taichi_forge as ti


@ti.func
def _transport(a, b, u):
    # Shortest rotation from a to b. Reject antipodal tangents upstream.
    k = a.cross(b)
    result = u + k.cross(u) + k.cross(k.cross(u)) / (1.0 + a.dot(b))
    return (result - result.dot(b) * b).normalized()


@ti.data_oriented
class Tube:
    """One shared ring per node. The circumferential UV seam is per corner."""

    def __init__(self, chains, world, chain, sides=8, *, indexed=False):
        self.path = chains
        self.w, self.c, self.sides = map(index, (world, chain, sides))
        if not 0 <= self.w < chains.worlds or not 0 <= self.c < chains.count or self.sides < 3:
            raise ValueError("invalid tube selection")
        self.first, self.stop = map(int, chains.offsets[self.c : self.c + 2])
        self.n = self.stop - self.first + 1
        if 2 * self.n * self.sides >= 2**31:
            raise ValueError("tube too large")
        self.tangent, self.axis = [ti.Vector.field(3, ti.f32, shape=self.n) for _ in range(2)]
        self.vertices, self.normal = [ti.Vector.field(3, ti.f32, shape=self.n * self.sides) for _ in range(2)]
        self.epoch = ti.field(ti.i32, shape=())
        m = self.sides
        i = np.arange((self.n - 1) * m, dtype="i")
        j = i // m * m + (i + 1) % m
        faces = np.column_stack((i, j, j + m, i, j + m, i + m)).reshape(-1, 3)
        self.surface = ti.Mesh(self.vertices, faces).faces
        self.rays = self.surface
        if indexed:
            self._rings(1)
            if not self.epoch[None]:
                raise ValueError("publish a valid pose before building the tree")
            self.rays = self.surface.build_bvh(self.vertices)

    def update(self, reset=0):
        self._rings(reset)
        if self.rays is not self.surface:
            self.rays.refit(self.vertices)

    @ti.func
    def _position(self, j):
        node = self.path.ids[self.first + ti.min(j, self.n - 2)][ti.cast(j == self.n - 1, ti.i32)]
        return self.path.x[self.path.row(self.w, node)]

    @ti.kernel
    def _rings(self, reset: ti.i32):
        """Transport the previous seed in time unless explicitly reseeded."""
        old = self.epoch[None]
        self.epoch[None] = 0
        if self.path.active(self.w, self.c):
            a = (self._position(1) - self._position(0)).normalized()
            u = ti.math.vec3(0.0)
            ok = 1
            if reset or old == 0:
                axis = ti.math.vec3(0.0, 0.0, 1.0)
                if ti.abs(a.z) > 0.9:
                    axis = ti.math.vec3(0.0, 1.0, 0.0)
                u = a.cross(axis).normalized()
            elif self.tangent[0].dot(a) > -0.9999:
                u = _transport(self.tangent[0], a, self.axis[0])
            else:
                ok = 0
            self.tangent[0], self.axis[0] = a, u
            prev = a
            for j in range(1, self.n):
                b = a
                if j < self.n - 1:
                    b = (self._position(j + 1) - self._position(j)).normalized()
                if a.dot(b) <= -0.9999:
                    ok = 0
                if ok:
                    tangent = (a + b).normalized()
                    if prev.dot(tangent) > -0.9999:
                        u = _transport(prev, tangent, u)
                        self.tangent[j], self.axis[j] = tangent, u
                        prev = tangent
                    else:
                        ok = 0
                a = b
            if ok:
                self.epoch[None] = self.path.version[self.w]
        for k in self.vertices:
            if self.epoch[None] != 0:
                j = k // self.sides
                theta = 2.0 * ti.math.pi * (k % self.sides) / self.sides
                u = self.axis[j]
                n = ti.cos(theta) * u + ti.sin(theta) * self.tangent[j].cross(u)
                self.normal[k] = n
                self.vertices[k] = self._position(j) + self.path.radius[self.c] * n

    @ti.func
    def pick(self, o, d, lo, hi, scalar: ti.template()):
        """Interpolate face corners, not a second nearest-centerline search."""
        face, i = -1, -1
        depth = ti.math.inf
        u, t, value = 0.0, 0.0, 0.0
        normal = ti.math.vec3(0.0)
        if self.epoch[None] != 0 and self.epoch[None] == self.path.version[self.w]:
            hit = self.rays.ray_cast(o, d, self.vertices, lo, hi)
            face = hit.face
            if face >= 0:
                depth = hit.t
                strip = face // 2
                i = self.first + strip // self.sides
                # At the seam, the following corner's u is 1 even though its
                # shared vertex index wraps to zero. Interpolate before wrapping.
                du = hit.weights.y
                t = hit.weights.z
                if face % 2 == 0:
                    du += hit.weights.z
                else:
                    t += hit.weights.y
                u = (strip % self.sides + du) / self.sides
                t = ti.min(1.0, ti.max(0.0, t))
                ids = self.surface.indices(hit.index)
                for k in ti.static(range(3)):
                    normal += hit.weights[k] * self.normal[ids[k]]
                normal = normal.normalized()
                nodes = self.path.ids[i]
                value = (1.0 - t) * scalar[self.path.row(self.w, nodes.x)] + t * scalar[self.path.row(self.w, nodes.y)]
        a = self.path.sample(self.w, self.c, i, t)
        return ti.Struct(sample=a, face=face, depth=depth, u=u, normal=normal, value=value)
