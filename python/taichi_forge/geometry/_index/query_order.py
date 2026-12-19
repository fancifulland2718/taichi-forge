"""Optional device-side scheduling for independent spatial queries."""

import taichi_forge as _ti

from .._core.storage import _positions
from .morton import morton30


def _check_points(points, count=None):
    if not isinstance(points, (_ti.Field, _ti.Ndarray)):
        raise TypeError("expected device query points")
    _positions(points)
    if count is not None and points.shape[0] != count:
        raise ValueError("query count does not match the order")


@_ti.data_oriented
class _QueryOrder:
    """Stable lane-to-input permutation, independent of the tree's leaf order."""

    def __init__(self, tree, points):
        _check_points(points)
        self._tree = tree
        self._count = points.shape[0]
        self._keys = _ti.field(_ti.u32, shape=self.count)
        self._rows = _ti.field(_ti.i32, shape=self.count)
        self._sort = _ti.algorithms.prepare_sort(self._keys, self._rows)
        self._update(points)

    @property
    def count(self):
        return self._count

    @_ti.func
    def index(self, lane):
        """Return the original input row for a lane in [0, count)."""
        return self._rows[lane]

    def update(self, points):
        """Refresh the permutation from the current root bounds and query points."""
        _check_points(points, self.count)
        self._update(points)

    def _update(self, points):
        if isinstance(points, _ti.Ndarray):
            self._encode_array(points)
        else:
            self._encode_field(points)
        self._sort.run()

    def append_update(self, builder, points):
        """Record the update after the point writer and before any consumers.

        Pass a fixed vec3f Field or a symbolic vec3f array. For a shorter
        array consume only the active prefix. Keep this order alive through
        replay and serialize writes to the same order.
        """
        if isinstance(points, _ti.Field):
            _check_points(points, self.count)
        persistent = self._sort.report()["persistent_recording_available"]
        sort = self._sort.record(persistent=persistent)
        if isinstance(points, _ti.Field):
            builder.dispatch(type(self)._encode_field, template_args={"self": self, "points": points})
        else:
            builder.dispatch(type(self)._encode_array, points, template_args={"self": self})
        builder.append_native(sort)

    @_ti.kernel
    def _encode_array(self, points: _ti.types.ndarray(_ti.math.vec3, 1)):
        self._encode(points)

    @_ti.kernel
    def _encode_field(self, points: _ti.template()):
        self._encode(points)

    @_ti.func
    def _encode(self, points: _ti.template()):
        for i in range(self.count):
            # One isotropic scale preserves locality in thin scenes. A
            # collapsed or empty root leaves all keys tied in input order.
            lo, hi = self._tree._lo[1], self._tree._hi[1]
            span = (hi - lo).max()
            key = _ti.u32(0)
            # Symbolic arrays have dynamic length. Keep absent rows after
            # all 30-bit keys without reading past the caller's allocation.
            if i >= points.shape[0]:
                key = _ti.u32(0x40000000)
            elif span > 0.0 and span < _ti.math.inf:
                xyz = (points[i] - lo) * (1023.0 / _ti.max(span, 1e-30))
                key = morton30(_ti.cast(_ti.min(1023.0, _ti.max(0.0, xyz)), _ti.i32))
            self._keys[i] = key
            self._rows[i] = i
