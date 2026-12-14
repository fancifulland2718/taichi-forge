"""Independent diagnostics. No hot-path counters in production."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch
from taichi_forge.geometry._queries.triangle import _ray_policy as _geo_ray_policy

from benchmarks.geometry_ray_boundary import INTERVALS, adjacent, arrays, endpoint_families, exact, ORDERS
from benchmarks.geometry_ray_precision import sweep


def compare(n, modes=("mixed", "full"), orders=ORDERS, families=None):
    vec = ti.types.ndarray(ti.math.vec3, 1)
    rows = {}
    out = ti.ndarray(ti.f32, shape=(n, 8))

    @ti.kernel
    def evaluate(
        x: ti.types.ndarray(ti.math.vec3, 2),
        o: vec,
        d: vec,
        lo: ti.f32,
        hi: ti.f32,
        policy: ti.template(),
        dst: ti.types.ndarray(ti.f32, 2),
    ):
        for i in range(o.shape[0]):
            ok, t, w, front, risk, integer = _geo_ray_dispatch(
                o[i], d[i], x[i, 0], x[i, 1], x[i, 2], lo, hi, policy
            )
            dst[i, 0] = ti.cast(ok, ti.f32)
            dst[i, 1] = t
            dst[i, 2] = ti.cast(risk, ti.f32)
            dst[i, 3] = ti.cast(integer, ti.f32)
            dst[i, 4] = ti.cast(front, ti.f32)
            for k in ti.static(range(3)):
                dst[i, k + 5] = w[k]

    for name, (tri, p, d) in (endpoint_families(n) if families is None else families):
        dirs = arrays(d)
        for step in (0, -1, 1):
            o = adjacent(p, step)
            origins = arrays(o)
            for lo, hi in INTERVALS:
                truth, depth = exact(tri, o, d, (lo, hi))
                for order in orders:
                    t = tri[:, order, :]
                    x = arrays(t)
                    a, b, c = t.astype(float).transpose(1, 0, 2)
                    front = (np.cross(b - a, c - a) * d).sum(1) < 0
                    fast = None
                    for mode in modes:
                        evaluate(x, origins, dirs, lo, hi, _geo_ray_policy(mode), out)
                        y = out.to_numpy()
                        hit = y[:, 0] > 0
                        bad = hit != truth
                        if fast is None:
                            fast = y.copy()
                        missed = (hit != (fast[:, 0] > 0)) & (fast[:, 2] == 0)
                        key = f"{mode}/{name}/{step}/{lo}{hi}/" + "".join(map(str, order))
                        rows[key] = dict(
                            miss=int((truth & bad).sum()),
                            extra=int((bad & ~truth).sum()),
                            first=int(np.argmax(bad)) if bad.any() else None,
                            rounded=int((truth & hit & (y[:, 1] != depth.astype(np.float32))).sum()),
                            orientation=int((truth & hit & ((y[:, 4] > 0) != front)).sum()),
                            skipped=int(missed.sum()),
                            risk=int(y[:, 2].sum()),
                            integer=int(y[:, 3].sum()),
                        )
        print(
            name,
            {j: sum(r[j] for k, r in rows.items() if name in k) for j in ("miss", "extra", "orientation", "skipped")},
            flush=True,
        )
    return rows


if __name__ == "__main__":
    sweep(compare)
