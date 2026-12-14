"""Closed endpoint payloads under shared-edge competition. Compare to exact stored inputs."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _finish_ray as _geo_finish_ray
from taichi_forge.geometry._queries.triangle import _ray_hit as _geo_ray_hit

from benchmarks.geometry_ray_boundary import ORDERS, arrays, exact
from benchmarks.geometry_ray_precision import sweep


def fixture(grazing=False):
    b, c, d = (
        np.array(
            [
                [824414, -111470, 750457],
                [-46194, 862202, 546688],
                [315554, 709304, -1202634],
            ],
            np.float32,
        )
        / 2.0**20
    )
    if grazing:
        s = 2.0**-20
        b, c, d = np.array([[1, s, 0], [0, 1, s], [1 + s, s, 0]], np.float32)
    a = np.zeros(3, np.float32)
    center = (b + c) / 4 - d / 2 if grazing else (b + c) / 2
    origins = np.repeat(center[None], 7, axis=0)
    for k in range(3):
        for j, sign in enumerate((-1, 1)):
            origins[2 * k + j + 1, k] = np.nextafter(center[k], np.float32(sign * np.inf))
    limits = np.array([[0, 1], [-1, 0], [0, 0], [-1, 1]], np.float32)
    return (
        np.array([[a, b, c], [b + c, c, b]]),
        np.tile(origins, (4, 1)),
        np.tile(d, (28, 1)),
        np.repeat(limits, 7, axis=0),
    )


def compare(n=6):
    x = ti.Vector.field(3, ti.f32, shape=6)
    s = ti.Mesh(x, [[0, 1, 2], [3, 4, 5]]).faces._with_ray_precision("mixed")
    tree = s.build_bvh(x)
    vec = ti.types.ndarray(ti.math.vec3, 1)
    out = ti.ndarray(ti.f32, shape=(28, 2, 6))

    @ti.kernel
    def query(
        o: vec,
        d: vec,
        bounds: ti.types.ndarray(ti.math.vec2, 1),
        y: ti.types.ndarray(ti.f32, 3),
    ):
        for i in range(o.shape[0]):
            lo, hi = bounds[i][0], bounds[i][1]
            for j in ti.static(range(2)):
                h = _geo_finish_ray(_geo_ray_hit(hi))
                if ti.static(j == 0):
                    h = s.ray_cast(o[i], d[i], x, lo, hi)
                else:
                    h = tree.ray_cast(o[i], d[i], x, lo, hi)
                y[i, j, 0] = ti.cast(h.face, ti.f32)
                y[i, j, 1] = h.t
                for k in ti.static(range(3)):
                    y[i, j, k + 2] = h.weights[k]
                y[i, j, 5] = ti.cast(h.front_facing, ti.f32)

    rows = {}
    for name in ("pair", "single", "grazing"):
        tri, o, d, bounds = fixture(name == "grazing")
        if name == "single":
            tri[1] = 4
        origins, directions, limits = arrays(o), arrays(d), arrays(bounds)
        row = dict(
            n=0,
            membership=0,
            source=0,
            illegal=0,
            depth=0,
            max_depth_error=0.0,
            endpoint=0,
            reconstruction=0,
            facing=0,
            max_error=0.0,
        )
        for order in ORDERS[:n]:
            for rev in (False, True):
                triangles = tri[:, order].copy()
                if rev:
                    triangles = triangles[::-1].copy()
                x.from_numpy(triangles.reshape(6, 3))
                tree._order.from_numpy(np.array([1, 0], np.int32))
                tree.refit(x)
                query(origins, directions, limits, out)
                data = out.to_numpy()
                valid, depth = map(np.array, zip(*(exact(t, o, d, bounds) for t in triangles)))
                keys = np.where(valid, depth.astype(np.float32), np.inf)
                want = np.where(valid.any(0), keys.argmin(0), -1)
                if order == ORDERS[0] and not rev:
                    row.update(first=data[0, :, :2].tolist(), reference=want[:7].tolist())
                for y in data.transpose(1, 0, 2):
                    face, t, w = y[:, 0].astype(int), y[:, 1], y[:, 2:5]
                    ok = face >= 0
                    ids = np.flatnonzero(ok)
                    a, b, c = triangles[face[ids]].astype(float).transpose(1, 0, 2)
                    front = (np.cross(b - a, c - a) * d[ids]).sum(1) < 0
                    q = np.einsum("ij,ijk->ik", w[ids].astype(float), triangles[face[ids]])
                    err = np.abs(o[ids] + t[ids, None].astype(float) * d[ids] - q).max(1)
                    row["n"] += len(y)
                    row["membership"] += int(np.count_nonzero(ok != (want >= 0)))
                    row["source"] += int(np.count_nonzero(ok & (want >= 0) & (face != want)))
                    row["illegal"] += int(
                        np.count_nonzero(ok & (~np.isfinite(t) | (t < bounds[:, 0]) | (t > bounds[:, 1])))
                    )
                    target = keys[face[ids], ids]
                    row["depth"] += int(np.count_nonzero(t[ids] != target))
                    row["max_depth_error"] = max(row["max_depth_error"], float(np.abs(t[ids] - target).max(initial=0)))
                    row["endpoint"] += int(np.count_nonzero((target == 0) & (t[ids] != 0)))
                    row["facing"] += int(np.count_nonzero(front != y[ids, 5]))
                    row["reconstruction"] += int(np.count_nonzero(~np.isfinite(err) | (err > 4e-7)))
                    row["max_error"] = max(row["max_error"], float(err.max(initial=0)))
        rows[name] = row
    return rows


if __name__ == "__main__":
    sweep(compare)
