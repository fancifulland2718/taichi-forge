from functools import cached_property as _cached_property

import numpy as _np
import taichi_forge as _ti

from .._queries.triangle import _empty_hit
from .._queries.triangle import _finish_hit
from .._queries.triangle import _finish_ray
from .._queries.triangle import _ray_hit
from .._core.storage import _positions
from .morton import _axis_bits, morton30


@_ti.func
def _descend(tree: _ti.template(), node, pending, p, d, t_min, ray: _ti.template(), best):
    left, right = node * 2, node * 2 + 1
    dl = tree._bound(left, p, d, t_min, ray)
    dr = tree._bound(right, p, d, t_min, ray)
    # One bit per descent says whether to try the sibling on return.
    # Its index is recovered from the heap. A rejected pair stays put.
    moved = _ti.min(dl, dr) <= best
    if moved:
        pending = pending * 2 + _ti.cast(_ti.max(dl, dr) <= best, _ti.i32)
        node = _ti.select(dl <= dr, left, right)
    return node, pending, moved


def _morton_order(centers):
    """Stable 30-bit Morton sort. Equal keys keep the surface table order."""
    low = centers.min(axis=0)
    # Keep the three axes in the same units. Scaling each axis to fill
    # the cube tears apart neighbours on a shallow, wrinkled surface.
    span = (centers.max(axis=0) - low).max()
    scale = 1023 / (span or 1)
    keys = _np.zeros(len(centers), dtype=_np.uint32)
    for axis, column in enumerate(centers.T):
        keys |= _axis_bits((column - low[axis]) * scale) << axis
    return _np.argsort(keys, kind="stable").astype(_np.int32)


def _triangle_centers(positions, ids):
    # Keep each axis contiguous through quantization. Widen before the
    # first addition, as in a float64 mean over the three stored corners.
    centers = _np.empty((len(ids), 3), dtype=_np.float64, order="F")
    a, b, c = ids.T
    for axis, column in enumerate(positions.T):
        _np.add(column[a], column[b], dtype=_np.float64, out=centers[:, axis])
        centers[:, axis] += column[c]
    centers /= 3.0
    return centers


def _refit_group_levels(cfg):
    """Number of complete branch levels that fit in one GPU workgroup."""
    if cfg.arch not in (_ti.cuda, _ti.vulkan):
        return 0
    lanes = cfg.default_gpu_block_dim
    if cfg.max_block_dim > 0:
        lanes = min(lanes, cfg.max_block_dim)
    if cfg.arch == _ti.vulkan:
        # Portable Vulkan AOT must fit the guaranteed 16 KiB of workgroup
        # storage. Each lane reserves two heap slots with two vec3f bounds.
        bytes_per_lane = 2 * 2 * 3 * _np.dtype(_np.float32).itemsize
        lanes = min(lanes, (16 * 1024) // bytes_per_lane)
    # The bottom row of L complete branch levels has 2**(L - 1) nodes.
    return max(0, int(lanes)).bit_length()


class _Heap:
    """Shared allocation and device Morton ordering for fixed-size trees.

    Subclasses provide validation, leaf bounds and one center per storage row.
    No traversal or query policy lives here.
    """

    def build_query_order(self, points):
        """Build a device Morton permutation for independent vec3f queries.

        Use i = order.index(lane) for both the input and the output row.
        Reuse it across kernels or refresh locality with order.update(points).
        This does not reorder the tree or modify the query points.
        """
        from .query_order import _QueryOrder

        return _QueryOrder(self, points)

    def _allocate(self, count, positions):
        self._n = count
        self.depth = (self._n - 1).bit_length()
        # Both the heap index and the pending-sibling mask fit signed i32.
        if self.depth > 30:
            raise ValueError("BVH exceeds the 30-level i32 traversal limit")
        self._validate(positions)
        self._order = _ti.field(_ti.i32, shape=self._n)
        self._lo = _ti.Vector.field(3, _ti.f32, shape=2 * self._n)
        self._hi = _ti.Vector.field(3, _ti.f32, shape=2 * self._n)

    @_ti.func
    def _fit(self, source: _ti.template()):
        # The leaf launch needs one lane per leaf, rounded up to a full
        # binary row. A singleton only needs its leaf writer.
        group_levels = _ti.static(_refit_group_levels(_ti.cfg))
        if _ti.static(0 < self.depth < group_levels):
            self._fit_top(source, self.depth, True)
        else:
            for i in range(self._n):
                self._lo[self._n + i], self._hi[self._n + i] = self._leaf_bounds(source, i)
            self._fit_branches(source, group_levels)

    @_ti.func
    def _fit_branches(self, source: _ti.template(), group_levels: _ti.template()):
        # Branches are [1, n). Large levels need a launch boundary before
        # their parents can consume results from other workgroups.
        cpu = _ti.static(_ti.cfg.arch == _ti.cpu)
        # Bound serial work to 4095 branches. Group only complete levels
        # when the leaves are produced by a separate launch.
        levels = _ti.static(
            min(self.depth, 12) if cpu else min(self._n.bit_length() - 1, group_levels)
        )
        for level in _ti.static(range(self.depth - 1, levels - 1, -1)):
            for i in range(1 << level, _ti.static(min(self._n, 2 << level))):
                self._lo[i] = _ti.min(self._lo[2 * i], self._lo[2 * i + 1])
                self._hi[i] = _ti.max(self._hi[2 * i], self._hi[2 * i + 1])

        if _ti.static(cpu and levels > 0):
            # Reverse heap order also covers a partially filled last level.
            end = _ti.static(min(self._n, 1 << levels))
            _ti.loop_config(serialize=True)
            for offset in range(end - 1):
                i = end - 1 - offset
                self._lo[i] = _ti.min(self._lo[2 * i], self._lo[2 * i + 1])
                self._hi[i] = _ti.max(self._hi[2 * i], self._hi[2 * i + 1])
        elif _ti.static(levels > 0):
            self._fit_top(source, levels, False)

    @_ti.func
    def _fit_top(self, source: _ti.template(), levels: _ti.template(), fused: _ti.template()):
        # Cache each node at its actual heap index. For a partially filled
        # bottom row some leaves also occupy slots in the row above it.
        width = _ti.static(int(1 << (levels if fused else levels - 1)))
        size = _ti.static(int(2 * width))
        partial = _ti.static(fused and width != self._n)
        _ti.loop_config(block_dim=width)
        for lane in range(width):
            lower = _ti.simt.block.SharedArray((size, 3), _ti.f32)
            upper = _ti.simt.block.SharedArray((size, 3), _ti.f32)
            lo, hi = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
            if _ti.static(not partial) or lane < self._n:
                i = _ti.static(self._n if fused else width) + lane
                if _ti.static(fused):
                    lo, hi = self._leaf_bounds(source, lane)
                else:
                    lo = _ti.min(self._lo[2 * i], self._lo[2 * i + 1])
                    hi = _ti.max(self._hi[2 * i], self._hi[2 * i + 1])
                self._lo[i], self._hi[i] = lo, hi
                for k in _ti.static(range(3)):
                    lower[i, k], upper[i, k] = lo[k], hi[k]
            stride = width
            while stride > 1:
                # All lanes reach each barrier, including unused leaf lanes.
                _ti.simt.block.sync()
                stride >>= 1
                j = stride + lane
                if lane < stride and (_ti.static(not partial) or j < self._n):
                    for k in _ti.static(range(3)):
                        lo[k] = _ti.min(lower[2 * j, k], lower[2 * j + 1, k])
                        hi[k] = _ti.max(upper[2 * j, k], upper[2 * j + 1, k])
                        lower[j, k], upper[j, k] = lo[k], hi[k]
                    self._lo[j], self._hi[j] = lo, hi

    def _prepare_rebuild(self):
        if _ti.cfg.arch not in (_ti.cpu, _ti.cuda, _ti.vulkan):
            raise RuntimeError("device BVH rebuild requires a native CPU, CUDA or Vulkan sort")
        if not hasattr(self, "_sort_plan"):
            self._keys = _ti.field(_ti.u32, shape=self._n)
            # A complete last level needs no rotation. Sort directly into
            # the order field already bound by refit and query graphs.
            self._rows = self._order if self._n == (1 << self.depth) else _ti.field(_ti.i32, shape=self._n)
            self._sort_plan = _ti.algorithms.prepare_sort(self._keys, self._rows)
            # A small tree already fits in one refit workgroup. Only run
            # a separate extent reduction for trees spanning more blocks.
            levels = _refit_group_levels(_ti.cfg)
            self._extent_bits = levels - 1 if 1 < levels <= self.depth else 0

    def _rebuild_device(self, positions):
        self._prepare_rebuild()
        if not self._extent_bits:
            self.refit(positions)
        if isinstance(positions, _ti.Ndarray):
            self._encode_array(positions)
        else:
            self._encode_field(positions)
        self._sort_plan.run()
        if self._rows is not self._order:
            self._install_order()
        self.refit(positions)

    def _append_rebuild(self, builder, positions):
        if isinstance(positions, _ti.Field):
            self._validate(positions)
        self._prepare_rebuild()
        persistent = self._sort_plan.report()["persistent_recording_available"]
        sort = self._sort_plan.record(persistent=persistent)
        if not self._extent_bits:
            self.append_refit(builder, positions)
        if isinstance(positions, _ti.Field):
            builder.dispatch(type(self)._encode_field, template_args={"self": self, "positions": positions})
        else:
            builder.dispatch(type(self)._encode_array, positions, template_args={"self": self})
        builder.append_native(sort)
        if self._rows is not self._order:
            builder.dispatch(type(self)._install_order, template_args={"self": self})
        self.append_refit(builder, positions)

    @_ti.func
    def _extent(self, positions: _ti.template(), bits: _ti.template()):
        width = _ti.static(1 << bits)
        passes = _ti.static((self.depth + bits - 1) // bits)
        for level in _ti.static(range(passes)):
            # Each pass reduces contiguous groups into the other half of
            # the old heap. The final refit replaces every temporary node.
            count = _ti.static(((self._n - 1) >> (bits * level)) + 1)
            groups = _ti.static(((count - 1) >> bits) + 1)
            # Choose the parity so the last result always lands at the root.
            dst = _ti.static(1 if (passes - level) % 2 else self._n)
            src = _ti.static(self._n if dst == 1 else 1)
            _ti.loop_config(block_dim=width)
            for i in range(groups * width):
                lane = i % width
                low = _ti.simt.block.SharedArray((width, 3), _ti.f32)
                high = _ti.simt.block.SharedArray((width, 3), _ti.f32)
                lo, hi = _ti.math.vec3(_ti.math.inf), _ti.math.vec3(-_ti.math.inf)
                if i < count:
                    if _ti.static(level == 0):
                        lo, hi = self._leaf_bounds(positions, i)
                    else:
                        lo, hi = self._lo[src + i], self._hi[src + i]
                stride = width
                while stride > 1:
                    stride >>= 1
                    # Retiring lanes publish once. Successive rounds use
                    # disjoint slots, so one barrier per round suffices.
                    if stride <= lane < 2 * stride:
                        for k in _ti.static(range(3)):
                            low[lane, k], high[lane, k] = lo[k], hi[k]
                    _ti.simt.block.sync()
                    if lane < stride:
                        for k in _ti.static(range(3)):
                            lo[k] = _ti.min(lo[k], low[lane + stride, k])
                            hi[k] = _ti.max(hi[k], high[lane + stride, k])
                if lane == 0:
                    self._lo[dst + i // width], self._hi[dst + i // width] = lo, hi
                _ti.simt.block.sync()

    @_ti.kernel
    def _encode_array(self, positions: _ti.types.ndarray(_ti.types.vector(3, _ti.f32), 1)):
        self._encode(positions)

    @_ti.kernel
    def _encode_field(self, positions: _ti.template()):
        self._encode(positions)

    @_ti.func
    def _encode(self, positions: _ti.template()):
        if _ti.static(self._extent_bits > 0):
            self._extent(positions, self._extent_bits)
        for i in range(self._n):
            center = self._center(positions, i)
            span = (self._hi[1] - self._lo[1]).max()
            coords = (center - self._lo[1]) * (1023.0 / _ti.max(span, 1e-30))
            x = _ti.cast(_ti.min(1023.0, _ti.max(0.0, coords)), _ti.i32)
            self._keys[i] = morton30(x)
            self._rows[i] = i

    @_ti.kernel
    def _install_order(self):
        for i in range(self._n):
            self._order[(i + (1 << self.depth) - self._n) % self._n] = self._rows[i]


@_ti.data_oriented
class _BVH(_Heap):
    """Complete binary heap. Nodes [1,n) are branches, [n,2n) are leaves.

    There is one mutable set of bounds. Always submit refit(x) before
    querying another binding or after a write to x, even at the same address.
    """

    def __init__(self, surface, positions):
        self.surface = surface
        self._allocate(surface.count, positions)
        self.rebuild(positions)

    def _validate(self, positions):
        if not isinstance(positions, (_ti.Field, _ti.Ndarray)):
            raise TypeError("BVH requires device positions, e.g. mesh.positions")
        _positions(positions, self.surface._vertex_count)

    def rebuild(self, positions, *, method="host"):
        """Reorder leaves in place using host sorting or a native device sort."""
        self._validate(positions)
        if method == "device":
            self._rebuild_device(positions)
            return
        if method != "host":
            raise ValueError("BVH rebuild method must be 'host' or 'device'")
        ids = self.surface.vertices.to_numpy()
        if self.surface._mapped:
            ids = self.surface._map.to_numpy()[ids]
        centers = _triangle_centers(positions.to_numpy(), ids)
        order = _morton_order(centers)
        # The deepest leaves occur first in a left-to-right traversal.
        self._order.from_numpy(_np.roll(order, (1 << self.depth) - self._n))
        self.refit(positions)

    @_ti.func
    def _center(self, positions: _ti.template(), i):
        ids = self.surface.indices(i)
        return (positions[ids[0]] + positions[ids[1]] + positions[ids[2]]) / 3.0

    def append_rebuild(self, builder, positions):
        """Append a device Morton rebuild after the position writer.

        Bind a graph vec3f array or capture a fixed field. The graph may
        reserve private sort scratch. Keep this tree alive through replay.
        """
        self._append_rebuild(builder, positions)

    def append_refit(self, builder, positions):
        """Append refit after the last position writer and before any query.

        Pass a graph vec3f Ndarray argument shared with the query kernels,
        or a fixed vec3f Field. The tree must outlive the compiled graph.
        """
        if isinstance(positions, _ti.Field):
            self._validate(positions)

            @_ti.kernel
            def fit_field():
                self._fit(positions)

            builder.dispatch(fit_field)
        else:
            builder.dispatch(self._fit_array, positions)

    def refit(self, positions):
        """Submit a full device refit. No position readback or identity cache."""
        self._validate(positions)
        if isinstance(positions, _ti.Ndarray):
            self._fit_array(positions)
        else:
            self._fit_field(positions)

    @_cached_property
    def _fit_array(self):
        # A closure gives JIT and Graph the same one-argument kernel.
        @_ti.kernel
        def fit(positions: _ti.types.ndarray(_ti.types.vector(3, _ti.f32), 1)):
            self._fit(positions)

        return fit

    @_ti.kernel
    def _fit_field(self, positions: _ti.template()):
        self._fit(positions)

    @_ti.func
    def _leaf_bounds(self, positions: _ti.template(), i):
        ids = self.surface.indices(self._order[i])
        a, b, c = positions[ids[0]], positions[ids[1]], positions[ids[2]]
        return _ti.min(a, b, c), _ti.max(a, b, c)

    @_ti.func
    def _lower(self, node, p):
        d = _ti.max(self._lo[node] - p, p - self._hi[node], 0.0)
        # The primitive clamps its rounded point to this box. Round the
        # pruning bound down to accommodate contraction of the three squares.
        return d.norm_sqr() * (1.0 - 8.0 * 1.1920928955078125e-7)

    @_ti.func
    def _clip_axis(self, lo, hi, p, d, near, far):
        a, b = (lo - p) / d, (hi - p) / d
        enter, leave = _ti.min(a, b), _ti.max(a, b)
        # Only traversal is padded. Triangle tests use the original interval.
        return _ti.max(near, enter - _ti.abs(enter) * 1e-6), _ti.min(far, leave + _ti.abs(leave) * 1e-6)

    @_ti.func
    def _bound(self, node, p, d, t_min, ray: _ti.template()):
        if _ti.static(not ray):
            return self._lower(node, p)
        low, high = self._lo[node], self._hi[node]
        near, far = _ti.cast(t_min, _ti.f32), _ti.math.inf
        valid = True
        for k in _ti.static(range(3)):
            if _ti.static(_ti.cfg.arch == _ti.vulkan):
                # Avoid divergent branches and division by signed zero.
                # A parallel axis constrains containment but leaves t alone.
                parallel = d[k] == 0.0
                divisor = _ti.select(parallel, 1.0, d[k])
                a, b = self._clip_axis(low[k], high[k], p[k], divisor, near, far)
                outside = (p[k] < low[k]) | (p[k] > high[k])
                valid = valid & ~(parallel & outside)
                near, far = _ti.select(parallel, near, a), _ti.select(parallel, far, b)
            elif d[k] == 0.0:
                if p[k] < low[k] or p[k] > high[k]:
                    valid = False
            else:
                near, far = self._clip_axis(low[k], high[k], p[k], d[k], near, far)
        return _ti.select(valid and near <= far, near, _ti.math.inf)

    @_ti.func
    def ray_cast(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Use the current refit to find the smallest accepted ray parameter."""
        hit = _ray_hit(t_max)
        hit = self._walk(origin, positions, hit, True, direction, t_min)
        return _finish_ray(hit)

    @_ti.func
    def closest_point(self, p, positions: _ti.template(), max_distance=-1.0, with_delta: _ti.template() = False):
        """Query positions used in the last refit. Same contract as the scan.

        Set with_delta=True at compile time to retain the winning projection
        residual (query minus projection). A miss has a zero residual.
        """
        hit = _empty_hit(max_distance, _ti.static(self.surface._contact64), with_delta)
        hit = self._walk(p, positions, hit, False, p, 0.0, with_delta=with_delta)
        return _finish_hit(hit, with_delta)

    @_ti.func
    def occluded(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Test opaque visibility using the current refit. Stop at the first blocker."""
        hit = self._walk(origin, positions, _ray_hit(t_max), True, direction, t_min, True)
        return hit.index >= 0

    @_ti.func
    def _walk(
        self,
        p,
        positions: _ti.template(),
        hit,
        ray: _ti.template(),
        d,
        t_min,
        any_hit: _ti.template() = False,
        count: _ti.template() = False,
        with_delta: _ti.template() = False,
    ):
        best, t_max = 0.0, 0.0
        if _ti.static(ray):
            best = hit.t
            t_max = hit.t
        else:
            best = _ti.cast(hit.distance_squared, _ti.f32)
        nodes, leaves = 0, 0
        node, pending = 1, 0
        group_descent = _ti.static(not ray and _ti.cfg.arch in (_ti.cuda, _ti.vulkan))
        while node > 0:
            if _ti.static(count):
                nodes += 1
            ascend = True
            if _ti.static(group_descent):
                # Group internal visits so lanes at different depths can
                # reconverge before the more expensive triangle projection.
                while node < self._n:
                    node, pending, moved = _descend(self, node, pending, p, d, t_min, ray, best)
                    if not moved:
                        break
                    if _ti.static(count):
                        nodes += 1
            if node < self._n:
                if _ti.static(not group_descent):
                    node, pending, moved = _descend(self, node, pending, p, d, t_min, ray, best)
                    ascend = not moved
            else:
                i = self._order[node - self._n]
                if _ti.static(count):
                    leaves += 1
                if _ti.static(ray):
                    hit = self.surface._ray_candidate(p, d, positions, i, t_min, t_max, hit)
                    if _ti.static(any_hit):
                        if hit.index >= 0:
                            break
                    best = hit.t
                    if _ti.static(self.surface._policy & 2):
                        if hit.index >= 0 and not hit.resolved:
                            # Keep potential tie finalists reachable. The
                            # actual segment passed to each leaf is unchanged.
                            best = _ti.min(t_max, best + 8.0e-6 * _ti.abs(best))
                else:
                    hit = self.surface._consider(p, positions, i, hit, with_delta)
                    best = _ti.cast(hit.distance_squared, _ti.f32)
            if ascend:
                # Jump over empty levels when GPU lanes return from different depths.
                if _ti.static(_ti.cfg.arch in (_ti.cuda, _ti.vulkan)):
                    while True:
                        if pending == 0:
                            node = 0
                            break
                        # The lowest set bit locates the nearest pending sibling.
                        # Depth <= 30 keeps both masks and heap indices positive.
                        skip = 31 - _ti.math.clz(pending & -pending)
                        node = (node >> skip) ^ 1
                        pending = (pending >> skip) - 1
                        # Any-hit stops at the first blocker, so its bound
                        # cannot have tightened since we queued this sibling.
                        if _ti.static(any_hit):
                            break
                        elif self._bound(node, p, d, t_min, ray) <= best:
                            break
                else:
                    while node > 1:
                        if pending & 1:
                            pending -= 1
                            node = node ^ 1
                            # A nearer sibling may have tightened the bound.
                            if self._bound(node, p, d, t_min, ray) <= best:
                                break
                        node = node >> 1
                        pending = pending >> 1
                    if node == 1:
                        node = 0
        if _ti.static(count):
            return hit, nodes, leaves
        return hit
