"""Private fixed-size snapshots for nonperiodic, grouped radius queries."""

from operator import index

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64, has_i64


# Per-copy reduction priorities, distinct from published snapshot errors.
_REINDEX = 1
_INVALID_POSITION = 2


@ti.data_oriented
class RadiusIndex:
    """Build from host f32 positions. Consume rows inside kernels until the next rebuild.

    Source IDs are unique within a group. A distinct row at the same position
    is a neighbor. The center row itself is optional. No minimum-image convention.
    """

    def __init__(self, n, dim, radius, *, closed=True, include_self=False, buckets=None, capacity=0):
        n, dim, capacity = index(n), index(dim), index(capacity)
        size = 1 << (2 * n - 1).bit_length() if buckets is None else index(buckets)
        if n <= 0 or dim not in (2, 3) or size <= 0 or size & (size - 1) or max(n, size, capacity) >= 2**30:
            raise ValueError("expected positive size, 2D or 3D, and power-of-two bucket count")
        if capacity < 0 or (capacity and n > 46340):
            raise ValueError("invalid CSR capacity or worst-case i32 prefix overflow")
        if not 2.0**-30 <= radius <= 2.0**30:
            raise ValueError("radius outside supported range")
        if not (has_f64() and has_i64()):
            raise RuntimeError("radius comparison requires device f64 and i64 arithmetic")
        self.method = {ti.cpu: "cpu_native", ti.cuda: "cuda_device", ti.vulkan: "vulkan_native_radix_u32"}[ti.cfg.arch]
        self.n, self.dim, self.capacity = n, dim, capacity
        self.size, self.stencil = size, 3**dim
        self.radius = float(np.float32(radius))
        self.width = float(2.0 ** np.ceil(np.log2(self.radius)))
        self.closed, self.include_self = bool(closed), bool(include_self)
        self.x = ti.Vector.field(dim, ti.f32, shape=n)
        self.cell = ti.Vector.field(dim, ti.i32, shape=n)
        self.group = ti.field(ti.i32, shape=n)
        self.source = ti.field(ti.i32, shape=n)
        self.key = ti.field(ti.u32, shape=n)
        self.order = ti.field(ti.i32, shape=n)
        self.start = ti.field(ti.i32, shape=size)
        self.stop = ti.field(ti.i32, shape=size)
        self.status = ti.field(ti.i32, shape=())
        self.cached = ti.field(ti.i32, shape=())
        self.sort = ti.algorithms.SortWorkspace(max_items=n)
        if capacity:
            self.offset = ti.field(ti.i32, shape=n + 1)
            self.ids = ti.field(ti.i32, shape=capacity)
            self.scan = ti.algorithms.PrefixSumExecutor(n + 1)
        self.status[None] = 1
        self._bound = False

    def rebuild(self, positions, groups, sources):
        """Invalidate the previous cache even on bad input. Copy one snapshot."""
        self.status[None] = 1
        self.cached[None] = 0
        self._bound = False
        p, g, s = map(np.asarray, (positions, groups, sources))
        if p.shape != (self.n, self.dim) or p.dtype != np.float32:
            raise ValueError("expected f32 position rows")
        for a in (g, s):
            if a.shape != (self.n,) or a.dtype != np.int32:
                raise ValueError("expected i32 group and source vectors")
        if len(np.unique((g.astype(np.int64) << 32) | s.astype(np.uint32))) != self.n:
            raise ValueError("duplicate source ID within group")
        bits = p.view(np.uint32) & 0x7FFFFFFF
        if np.any((bits != 0) & (bits < 0x00800000)) or not np.isfinite(p).all():
            raise ValueError("nonfinite or subnormal position")
        cells = np.floor(p.astype(float) / self.width)
        if np.max(abs(cells)) >= 2**29:
            raise ValueError("cell coordinate out of range")
        self.x.from_numpy(p)
        self.cell.from_numpy(cells.astype("i"))
        self.group.from_numpy(g)
        self.source.from_numpy(s)
        self._install()
        self._bound = True

    def move(self, positions):
        """Update only coordinates from a same-order vec field. Preserve group and ID."""
        if (
            not self._bound
            or not isinstance(positions, ti.Field)
            or positions.shape != (self.n,)
            or positions.dtype != ti.f32
            or getattr(positions, "n", 0) != self.dim
            or getattr(positions, "m", 0) != 1
        ):
            self.cached[None] = 0
            self.status[None] = 1
            raise ValueError("expected a bound index and matching vec field")
        try:
            state = self._copy_positions(positions)
        except Exception:
            # A rejected launch must not leave an older CSR usable.
            self.cached[None] = 0
            self.status[None] = 1
            raise
        if state == _INVALID_POSITION:
            self.check()
        elif state == _REINDEX:
            self._install()

    @ti.kernel
    def _copy_positions(self, positions: ti.template()) -> ti.i32:
        # A change of cell requires sorting. Invalid coordinates take priority.
        state = 0
        for i in range(self.n):
            p = positions[i]
            for k in ti.static(range(self.dim)):
                bits = ti.bit_cast(p[k], ti.u32) & ti.u32(0x7FFFFFFF)
                v = ti.floor(ti.cast(p[k], ti.f64) / self.width)
                if bits >= ti.u32(0x7F800000) or (bits > 0 and bits < ti.u32(0x00800000)) or ti.abs(v) >= 2**29:
                    ti.atomic_max(state, _INVALID_POSITION)
                else:
                    cell = ti.cast(v, ti.i32)
                    if self.cell[i][k] != cell:
                        ti.atomic_max(state, _REINDEX)
                        self.cell[i][k] = cell
            self.x[i] = p
        # A failed update may have partially changed the cell field. Rebuild
        # its directory on recovery even if the next copy changes no cells.
        if self.status[None] != 0:
            state = ti.max(state, _REINDEX)
        self.status[None] = ti.cast(state != 0, ti.i32)
        self.cached[None] = 0
        return state

    def _install(self):
        self._encode()
        ti.algorithms.sort(self.key, self.order, method=self.method, workspace=self.sort)
        self._ranges()

    @ti.func
    def _hash(self, c, g):
        h = ti.cast(g, ti.u32) * ti.u32(0x9E3779B1)
        for k in ti.static(range(self.dim)):
            h = h * ti.u32(16777619) + ti.cast(c[k], ti.u32)
        h = (h ^ (h >> 16)) * ti.u32(0x7FEB352D)
        return ti.cast((h ^ (h >> 15)) & ti.u32(self.size - 1), ti.i32)

    @ti.kernel
    def _encode(self):
        for i in range(self.n):
            self.key[i] = ti.cast(self._hash(self.cell[i], self.group[i]), ti.u32)
            self.order[i] = i
        for i in range(self.size):
            self.start[i] = 0
            self.stop[i] = 0

    @ti.kernel
    def _ranges(self):
        for i in range(self.n):
            h = ti.cast(self.key[i], ti.i32)
            if i == 0 or self.key[ti.max(i - 1, 0)] != self.key[i]:
                self.start[h] = i
            if i == self.n - 1 or self.key[ti.min(i + 1, self.n - 1)] != self.key[i]:
                self.stop[h] = i + 1
        self.status[None] = 0

    @ti.func
    def bucket(self, i, slot):
        """Half-open sorted interval. Hash hits alone do not establish membership."""
        c = self.cell[i]
        for k in ti.static(range(self.dim)):
            c[k] += slot // ti.static(3**k) % 3 - 1
        h = self._hash(c, self.group[i])
        return ti.Struct(cell=c, begin=self.start[h], end=self.stop[h])

    @ti.func
    def member(self, i, j, c):
        return self.group[i] == self.group[j] and (self.cell[j] == c).all()

    @ti.func
    def within(self, i, j):
        """Same-group pair predicate, also usable for a brute-force control."""
        yes = 0
        if self.group[i] == self.group[j] and (ti.static(self.include_self) or i != j):
            a, b = ti.cast(self.x[i], ti.f64), ti.cast(self.x[j], ti.f64)
            r = ti.cast(self.radius, ti.f64)
            d = (a - b).norm_sqr()
            if ti.abs(d - r * r) > r * r * 1.0e-13:
                yes = ti.cast(d < r * r, ti.i32)
            else:
                # Exact dyadic comparison in a narrow band. Only differing
                # components need to lie on the shared lattice.
                scale = ti.cast(2.0**29 / self.width, ti.f64)
                limit = ti.cast(r * scale, ti.i64)
                total = ti.cast(0, ti.i64)
                valid = 1
                for k in ti.static(range(self.dim)):
                    if a[k] != b[k]:
                        u, v = a[k] * scale, b[k] * scale
                        if ti.floor(u) != u or ti.floor(v) != v:
                            valid = 0
                        diff = ti.cast(u - v, ti.i64)
                        total += diff * diff
                if valid == 0:
                    ti.atomic_max(self.status[None], 2)
                else:
                    yes = ti.cast(total < limit * limit or (ti.static(self.closed) and total == limit * limit), ti.i32)
        return yes

    @ti.func
    def accepts(self, i, j, c):
        hit = 0
        if self.member(i, j, c):
            hit = self.within(i, j)
        return hit

    def check(self, *, cached=False):
        """Call after consumption, before trusting any output."""
        code = self.status[None]
        if code:
            raise ValueError(
                {1: "invalid snapshot", 2: "unresolved radius comparison", 3: "CSR capacity exceeded", 4: "stale CSR"}[
                    code
                ]
            )
        if cached and not self.cached[None]:
            raise ValueError("stale CSR")

    @ti.kernel
    def _edges(self, write: ti.template()):
        for i in range(self.n):
            count = 0
            for k in range(self.stencil):
                bucket = self.bucket(i, k)
                for z in range(bucket.begin, bucket.end):
                    j = self.order[z]
                    if self.accepts(i, j, bucket.cell):
                        if ti.static(write):
                            self.ids[self.offset[i] + count] = j
                        count += 1
            if ti.static(not write):
                self.offset[i + 1] = count

    def cache(self):
        """Optional bounded directed CSR. Publish only a complete generation."""
        if not self.capacity:
            raise ValueError("CSR disabled")
        self.check()
        self.cached[None] = 0
        self.offset[0] = 0
        self._edges(False)
        self.check()
        self.scan.run(self.offset)
        total = self.offset[self.n]
        if total > self.capacity:
            self.status[None] = 3
            self.check()
        self._edges(True)
        self.cached[None] = 1
        return total

    @ti.func
    def neighbors(self, i):
        lo, hi = 0, 0
        if self.cached[None] != 0:
            lo, hi = self.offset[i], self.offset[i + 1]
        else:
            ti.atomic_max(self.status[None], 4)
        return lo, hi
