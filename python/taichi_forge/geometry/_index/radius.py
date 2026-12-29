"""Fixed-size snapshots for nonperiodic, grouped radius queries."""

from operator import index
from typing import NamedTuple

import numpy as np

import taichi_forge as ti

from .._core.capabilities import has_f64, has_i64
from .._core.topology import _frozen, _inverse
from .point_rows import point_rows


# Per-copy reduction priorities, distinct from published snapshot errors.
_REINDEX = 1
_INVALID_POSITION = 2
_MASK_BITS = 32  # One u32 per lane, independent of the workgroup width.


class _VoxelGroups(NamedTuple):
    keys: np.ndarray
    offsets: np.ndarray
    members: np.ndarray
    inverse: np.ndarray
    sources: np.ndarray


@ti.func
def _compare_radius(a, b, ri, rj, scale, closed):
    yes, unresolved = 0, 0
    r = ri + rj
    d = (a - b).norm_sqr()
    if ti.abs(d - r * r) > r * r * 1.0e-13:
        yes = ti.cast(d < r * r, ti.i32)
    else:
        # Exact dyadic comparison in a narrow band. Only differing
        # components need to lie on the shared lattice.
        limit = ti.cast(r * scale, ti.i64)
        total = ti.cast(0, ti.i64)
        # The rounded sum alone can land on the lattice even if a
        # much smaller radius was lost. Recover it by subtraction.
        valid = ti.cast(limit, ti.f64) == r * scale and r - ti.max(ri, rj) == ti.min(ri, rj)
        for k in ti.static(range(a.n)):
            if a[k] != b[k]:
                u, v = a[k] * scale, b[k] * scale
                if ti.floor(u) != u or ti.floor(v) != v:
                    valid = False
                diff = ti.cast(u - v, ti.i64)
                total += diff * diff
        if valid == 0:
            unresolved = 1
        else:
            yes = ti.cast(total < limit * limit or (closed and total == limit * limit), ti.i32)
    return yes, unresolved, d


@ti.data_oriented
class RadiusIndex:
    """Build from host f32 positions. Refresh after every coordinate change.

    Source IDs are unique within a group. A distinct row at the same position
    is a neighbor. By default pairs are directed, closed and exclude self.
    Set unordered=True for one pair per distinct source, smaller ID first.
    Rebuild after changing row order or labels. Use move for same-order updates.
    Check the snapshot before trusting results. No minimum-image convention.
    """

    def __init__(self, n, dim, radius, *, closed=True, include_self=False, buckets=None, capacity=0, unordered=False):
        n, dim, capacity = index(n), index(dim), index(capacity)
        size = 1 << (2 * n - 1).bit_length() if buckets is None else index(buckets)
        if n <= 0 or dim not in (2, 3) or size <= 0 or size & (size - 1) or max(n, size, capacity) >= 2**30:
            raise ValueError("expected positive size, 2D or 3D, and power-of-two bucket count")
        if capacity < 0:
            raise ValueError("invalid CSR capacity")
        if not 2.0**-30 <= radius <= 2.0**30:
            raise ValueError("radius outside supported range")
        if not (has_f64() and has_i64()):
            raise RuntimeError("radius comparison requires device f64 and i64 arithmetic")
        if unordered and include_self:
            raise ValueError("unordered pairs exclude self")
        self.unordered = bool(unordered)
        self.method = {ti.cpu: "cpu_native", ti.cuda: "cuda_device", ti.vulkan: "vulkan_native_radix_u32"}[ti.cfg.arch]
        self.n, self.dim, self.capacity = n, dim, capacity
        self.size, self.stencil = size, 3**dim
        # The 3D stencil fills most of a power-of-two workgroup. Keep
        # shorter 2D rows and configurations with a smaller limit serial.
        self._lanes = 1
        if capacity and dim == 3 and ti.cfg.arch in (ti.cuda, ti.vulkan):
            lanes = 1 << (self.stencil - 1).bit_length()
            if n * lanes < 2**31 and (ti.cfg.max_block_dim <= 0 or lanes <= ti.cfg.max_block_dim):
                self._lanes = lanes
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
            self._guard_scan = n * n >= 2**31
            if self._guard_scan:
                self._edge_count = ti.field(ti.u32, shape=())
        self.status[None] = 1
        self._bound = False
        self._consuming = False

    def _require_idle(self):
        if self._consuming:
            raise RuntimeError("cannot replace a snapshot during CSR consumption")

    def rebuild(self, positions, groups, sources):
        """Invalidate the previous cache even on bad input. Copy one snapshot."""
        self._require_idle()
        self.status[None] = 1
        self.cached[None] = 0
        self._bound = False
        p, g, s = point_rows(positions, groups, sources, shape=(self.n, self.dim))
        cells = np.floor(p.astype(float) / self.width)
        if np.max(abs(cells)) >= 2**29:
            raise ValueError("cell coordinate out of range")
        self.x.from_numpy(p)
        self.cell.from_numpy(cells.astype("i"))
        self.group.from_numpy(g)
        self.source.from_numpy(s)
        self._install()
        self._bound = True

    def voxel_groups(self):
        """Return a detached read-only host snapshot of the occupied cells.

        Keys are (group, *cell) in first input occurrence order. Members of
        voxel v are input rows members[offsets[v]:offsets[v+1]], in order.
        For input row i, inverse[i] is its voxel and sources[i] its source ID.
        Serialize with updates and request another snapshot after a change.
        """
        self.check()
        # Hash collisions are harmless here. Read the full signed keys from
        # the current directory without changing its sort or cached edges.
        rows = np.column_stack((self.group.to_numpy(), self.cell.to_numpy()))
        _, first, labels = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty(len(first), dtype=np.int32)
        rank[order] = np.arange(len(first), dtype=np.int32)
        inverse = rank[labels.ravel()]
        offsets, members = _inverse(inverse, len(first))
        return _VoxelGroups(
            _frozen(rows[first[order]]),
            _frozen(offsets.astype(np.int32)),
            _frozen(members),
            _frozen(inverse),
            _frozen(self.source.to_numpy()),
        )

    def move(self, positions):
        """Update only coordinates from a same-order vec field. Preserve group and ID."""
        self._require_idle()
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
        return self._within(i, j, ti.cast(self.radius, ti.f64), ti.f64(0.0))

    @ti.func
    def _within(self, i, j, ri, rj):
        yes = 0
        eligible = ti.static(self.include_self) or i != j
        if ti.static(self.unordered):
            eligible = self.source[i] < self.source[j]
        if self.group[i] == self.group[j] and eligible:
            a, b = ti.cast(self.x[i], ti.f64), ti.cast(self.x[j], ti.f64)
            yes, unresolved, _ = _compare_radius(a, b, ri, rj, ti.f64(2.0**29 / self.width), self.closed)
            if unresolved:
                ti.atomic_max(self.status[None], 2)
        return yes

    @ti.func
    def accepts(self, i, j, c):
        hit = 0
        if self.member(i, j, c):
            hit = self.within(i, j)
        return hit

    @ti.kernel
    def _cache_report(self, require_cached: ti.i32) -> ti.i32:
        # A complete prefix is nonnegative. Reserve negative results for
        # errors so checking the total needs only one device readback.
        code = self.status[None]
        if require_cached and not self.cached[None] and code == 0:
            code = 4
        return ti.select(code == 0, self.offset[self.n], -code)

    def _check_cache(self, require_cached):
        total = self._cache_report(int(require_cached))
        if total < 0:
            self._error(-total)
        return total

    @staticmethod
    def _error(code):
        raise ValueError(
            {1: "invalid snapshot", 2: "unresolved radius comparison", 3: "CSR capacity exceeded", 4: "stale CSR"}[code]
        )

    def check(self, *, cached=False):
        """Call after consumption, before trusting any output."""
        if cached and self.capacity:
            self._check_cache(True)
        else:
            code = self.status[None]
            if code or cached:
                self._error(code or 4)

    @ti.func
    def _bucket_edges(self, i, bucket, dst, write: ti.template(), radii: ti.template()):
        count, mask = 0, ti.u32(0)
        for z in range(bucket.begin, bucket.end):
            j = self.order[z]
            hit = 0
            if ti.static(radii is None):
                hit = self.accepts(i, j, bucket.cell)
            elif self.member(i, j, bucket.cell):
                hit = self._within(i, j, ti.cast(radii[i], ti.f64), ti.cast(radii[j], ti.f64))
            if hit:
                if ti.static(write):
                    self.ids[dst + count] = j
                count += 1
                if ti.static(self._lanes > 1 and not write):
                    # Long buckets ignore the mask. Keep every shift defined.
                    mask |= ti.u32(1) << ((z - bucket.begin) % _MASK_BITS)
        return count, mask

    @ti.kernel
    def _edges(self, write: ti.template(), radii: ti.template(), guard_fill: ti.template()):
        # Do not traverse a poisoned snapshot. Preserve the original error.
        ready = True
        if ti.static(not write):
            self.cached[None] = 0
            self.offset[0] = 0
            if ti.static(radii is not None):
                # Validate even isolated rows. Otherwise a pair outside the
                # stencil could disappear without ever testing its radii.
                for i in range(self.n):
                    r = radii[i]
                    bits = ti.bit_cast(r, ti.u32) & ti.u32(0x7FFFFFFF)
                    invalid = bits >= ti.u32(0x7F800000) or (bits != 0 and bits < ti.u32(0x00800000))
                    if invalid or r < 0 or r > self.radius * 0.5:
                        ti.atomic_max(self.status[None], 1)
            ready = self.status[None] == 0
        elif ti.static(guard_fill):
            # The consumer path has no host read between scan and fill.
            # Gate the whole fill, including the first row that would fit.
            if self.status[None] == 0 and self.offset[self.n] > self.capacity:
                self.status[None] = 3
            ready = self.status[None] == 0
        if ti.static(self._lanes > 1):
            # A full workgroup owns one center. Padding lanes contribute
            # zero so the exclusive prefix preserves the serial slot order.
            ti.loop_config(block_dim=self._lanes)
            for task in range(self.n * self._lanes):
                i, slot = task // self._lanes, task % self._lanes
                bucket = self.bucket(i, slot)
                count, mask = 0, ti.u32(0)
                if ready and slot < self.stencil:
                    count, mask = self._bucket_edges(i, bucket, 0, False, radii)
                prefix, total = ti.algorithms.workgroup_exclusive_sum(count, self._lanes)
                if ti.static(write):
                    dst = self.offset[i] + prefix
                    # Emit set bits in bucket order. Longer buckets can
                    # have arbitrarily many hits, so revisit them in full.
                    if bucket.end - bucket.begin <= _MASK_BITS:
                        while mask != 0:
                            # The bits below the first hit change from 0 to 1.
                            prev = mask - ti.u32(1)
                            local = ti.cast(ti.math.popcnt(prev & ~mask), ti.i32)
                            self.ids[dst] = self.order[bucket.begin + local]
                            mask &= prev
                            dst += 1
                    elif count:
                        self._bucket_edges(i, bucket, dst, True, radii)
                elif slot == 0:
                    self.offset[i + 1] = total
        else:
            for i in range(self.n):
                count, dst = 0, 0
                if ti.static(write):
                    dst = self.offset[i]
                if ready:
                    for slot in range(self.stencil):
                        bucket = self.bucket(i, slot)
                        hits, _ = self._bucket_edges(i, bucket, dst + count, write, radii)
                        count += hits
                if ti.static(not write):
                    self.offset[i + 1] = count
        if ti.static(write):
            self.cached[None] = ti.cast(self.status[None] == 0, ti.i32)

    @ti.kernel
    def _check_counts(self) -> ti.i32:
        # All row counts are nonnegative and <= n. The first reservation
        # crossing capacity starts at <= capacity and ends below 2**31.
        # Latch that crossing even if subsequent u32 additions wrap. Only a
        # successful total can authorize the i32 scan and the fill.
        self._edge_count[None] = ti.u32(0)
        overflow = 0
        for i in range(self.n):
            count = ti.cast(self.offset[i + 1], ti.u32)
            start = ti.atomic_add(self._edge_count[None], count)
            if start + count > ti.u32(self.capacity):
                ti.atomic_max(overflow, 1)
        if overflow and self.status[None] == 0:
            self.status[None] = 3
        return self.status[None]

    def cache(self, *, radii=None, consume=None):
        """Publish a complete CSR and return its edge count.

        By default use the fixed cutoff. For sphere pairs pass a same-order
        scalar f32 Field with 0 <= radii[i] <= radius/2. The cutoff becomes
        the sum of the two radii with the same open/closed convention.
        Serialize writes to the input until completion and recache on change.
        Direct traversal with accepts() always uses the fixed cutoff.

        Optionally pass a zero-argument callable launching consumers of
        neighbors(). It may run with empty ranges on failure. Write scratch
        results only. The count is returned after the final status check.
        Discard all outputs on error. Do not update or recache in consume.
        """
        self._require_idle()
        if not self.capacity:
            raise ValueError("CSR disabled")
        if radii is not None and (
            not isinstance(radii, ti.Field)
            or radii.shape != (self.n,)
            or radii.dtype != ti.f32
            or hasattr(radii, "n")
        ):
            self.cached[None] = 0
            self.status[None] = 1
            raise ValueError("expected one f32 radius per row")
        try:
            self._edges(False, radii, False)
        except Exception:
            self.cached[None] = 0
            self.status[None] = 1
            raise
        if self._guard_scan:
            code = self._check_counts()
            if code:
                self._error(code)
        self.scan.run(self.offset)
        if consume is not None:
            self._edges(True, radii, True)
            self._consuming = True
            try:
                consume()
            except Exception:
                self.cached[None] = 0
                self.status[None] = 1
                raise
            finally:
                self._consuming = False
            return self._check_cache(True)
        total = self._check_cache(False)
        if total > self.capacity:
            self.status[None] = 3
            self._error(3)
        self._edges(True, radii, False)
        return total

    @ti.func
    def neighbors(self, i):
        lo, hi = 0, 0
        if self.cached[None] != 0 and self.status[None] == 0:
            lo, hi = self.offset[i], self.offset[i + 1]
        elif self.status[None] == 0:
            ti.atomic_max(self.status[None], 4)
        return lo, hi
