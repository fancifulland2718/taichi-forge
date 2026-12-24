"""Host input contract shared by grouped point queries."""

import numpy as np


def point_rows(positions, groups, sources, *, shape=None):
    p, g, s = map(np.asarray, (positions, groups, sources))
    if (
        p.ndim != 2
        or p.shape[1] not in (2, 3)
        or not 0 < len(p) < 2**30
        or (shape is not None and p.shape != shape)
        or p.dtype != np.float32
    ):
        raise ValueError("expected f32 position rows")
    for a in (g, s):
        if a.shape != (len(p),) or a.dtype != np.int32:
            raise ValueError("expected i32 group and source vectors")
    if len(np.unique((g.astype(np.int64) << 32) | s.astype(np.uint32))) != len(p):
        raise ValueError("duplicate source ID within group")
    bits = p.view(np.uint32) & 0x7FFFFFFF
    if np.any((bits != 0) & (bits < 0x00800000)) or not np.isfinite(p).all():
        raise ValueError("nonfinite or subnormal position")
    return p, g, s
