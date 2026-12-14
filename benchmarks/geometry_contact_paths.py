"""Scan and reversed BVH against stored-bit projections, gather and reaction."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _empty_hit as _geo_empty_hit

from benchmarks.geometry_contact_precision import reference, samples
from benchmarks.geometry_ray_precision import sweep


def compare(n=128):
    mapping = np.array([4, 0, 3, 5, 1, 2], np.int32)
    x = ti.Vector.field(3, ti.f32, shape=6)
    s = ti.Mesh(x, [[0, 1, 2], [3, 4, 5]], vertex_map=mapping).faces._with_contact_precision()
    tree = s.build_bvh(x)
    tree._order.from_numpy(np.array([1, 0], np.int32))
    forces = [ti.Vector.field(3, ti.f32, shape=6) for _ in range(2)]
    attr = ti.field(ti.f32, shape=6)
    data = np.array([0.25, 1.0, 0.625, 0.0, 0.5, 1.0], np.float32)
    attr.from_numpy(data[np.argsort(mapping)])
    load = np.array([0.5, -1.0, 2.0])
    output = ti.Vector.field(9, ti.f32, shape=2)

    @ti.kernel
    def query(p: ti.math.vec3, r: ti.f32):
        for j in ti.static(range(2)):
            for k in range(6):
                forces[j][k] = ti.math.vec3(0)
            hit = _geo_empty_hit(r)
            if ti.static(j == 0):
                hit = s.closest_point(p, x, r)
            else:
                hit = tree.closest_point(p, x, r)
            v = 0.0
            if hit.index >= 0:
                v = s.interpolate(hit, attr)
                s.scatter_add(hit, ti.math.vec3(0.5, -1.0, 2.0), forces[j])
            output[j] = ti.Vector(
                [
                    hit.face,
                    hit.distance_squared,
                    hit.weights.x,
                    hit.weights.y,
                    hit.weights.z,
                    hit.point.x,
                    hit.point.y,
                    hit.point.z,
                    v,
                ]
            )

    rows = {}
    for label, p, a, b, r in samples(n):
        p = p.astype(np.float32)
        tri = np.stack([a, b]).astype(np.float32)
        ref = [reference(p, f) for f in tri]
        k = int(ref[1][0] < ref[0][0])
        dist, w, gap = ref[k]
        face = k if dist <= r * r else -1
        xyz = tri.reshape(6, 3)
        x.from_numpy(xyz[np.argsort(mapping)])
        tree.refit(x)
        query(p, r)
        results = output.to_numpy().astype(float)
        for j, y in enumerate(results):
            key = label + ("/scan" if j == 0 else "/bvh")
            row = rows.setdefault(
                key,
                dict(
                    n=0,
                    winner=0,
                    region=0,
                    distance=0.0,
                    point=0.0,
                    attribute=0.0,
                    weight=0.0,
                    force=0.0,
                    net=0.0,
                    moment=0.0,
                    work=0.0,
                ),
            )
            row["n"] += 1
            f = forces[j].to_numpy()[mapping].astype(float)
            if int(y[0]) != face:
                row["winner"] += 1
                continue
            if face < 0:
                assert np.isinf(y[1]) and not f.any()
                continue
            assert np.isfinite(y).all() and np.isfinite(f).all()
            target = p.astype(float) - gap
            expected = np.zeros_like(f)
            expected[3 * k : 3 * k + 3] = w[:, None] * load
            value = w @ data[3 * k : 3 * k + 3]
            origin = np.array([0.125, 0.25, -0.5])
            if label == "edge":
                row["region"] += int(np.any((y[2:5] > 0) != (w > 0)))
            errors = dict(
                distance=abs(y[1] ** 0.5 - float(dist) ** 0.5),
                point=np.abs(y[5:8] - target).max(),
                attribute=abs(value - y[8]),
                net=abs(f.sum(0) - load).max(),
                moment=abs(np.cross(xyz - origin, f).sum(0) - np.cross(target - origin, load)).max(),
                work=abs((data @ f).sum() - value * load.sum()),
            )
            # Nonunique degenerate weights are checked through linear observables.
            if label != "segment":
                errors.update(weight=abs(y[2:5] - w).max(), force=abs(f - expected).max())
            for name, e in errors.items():
                row[name] = max(row[name], float(e))
    return rows


if __name__ == "__main__":
    sweep(compare)
