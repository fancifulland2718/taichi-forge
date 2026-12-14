"""Public traversal vs primitive decisions with reversed leaf order and depth ties."""

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch
from taichi_forge.geometry._queries.triangle import _ray_policy as _geo_ray_policy

from benchmarks.geometry_ray_boundary import ORDERS, INTERVALS, adjacent, arrays, endpoint_families, exact
from benchmarks.geometry_ray_precision import sweep


def affine(n):
    # Holdout with independent translations, general linear maps and
    # non-unit signed binary endpoints. Every constructed component is exact.
    rng = np.random.default_rng(817351)
    mat = rng.integers(-4096, 4097, (n, 3, 3)) / 8192 + np.eye(3)
    a = rng.integers(-256, 257, (n, 3)) / 1024
    b, c, d = [a + mat[:, 0], a + mat[:, 1], -mat[:, 2]]
    return np.stack([a, b, c], axis=1).astype(np.float32), d.astype(np.float32)


def affine_probe(n):
    tri, d = affine(n)
    a, b, c = tri.transpose(1, 0, 2)
    p = a / 4 + b / 4 + c / 2
    vec = ti.types.ndarray(ti.math.vec3, 1)
    result = ti.ndarray(ti.f32, shape=(n, 6))
    policy = _geo_ray_policy("mixed")

    @ti.kernel
    def cast(x: ti.types.ndarray(ti.math.vec3, 2), o: vec, v: vec, t: ti.f32, out: ti.types.ndarray(ti.f32, 2)):
        for i in range(o.shape[0]):
            h, z, w, front, risk, _ = _geo_ray_dispatch(o[i], v[i], x[i, 0], x[i, 1], x[i, 2], t, t, policy)
            out[i, 0] = ti.cast(h, ti.f32)
            out[i, 1] = z
            out[i, 2] = ti.cast(front, ti.f32)
            out[i, 3] = w[1]
            out[i, 4] = ti.cast(risk, ti.f32)
            out[i, 5] = w[2]

    wrong = 0
    for t in (-0.75, 1.5):
        for step in (-1, 0, 1):
            o = adjacent(p - t * d, step)
            truth, _ = exact(tri, o, d, (t, t))
            for order in ORDERS:
                cast(arrays(tri[:, order]), arrays(o), arrays(d), t, result)
                y = result.to_numpy()
                wrong += int(((y[:, 0] > 0) != truth).sum())
    return dict(count=n * 36, wrong=wrong)


def public(n, mode="mixed", sample=12):
    x = ti.Vector.field(3, ti.f32, shape=7)
    faces = [[0, 1, 2], [5, 4, 3], [6, 6, 6], [6, 6, 6]]
    original = ti.Mesh(x, faces).faces
    s = original._with_ray_precision(mode)
    assert original.vertices is s.vertices
    tree = s.build_bvh(x)
    tree._order.from_numpy(np.array([1, 2, 0, 3], np.int32))
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def query(o: vec, d: vec, bounds: ti.types.ndarray(ti.math.vec2, 1), y: ti.types.ndarray(ti.f32, 2)):
        for i in range(o.shape[0]):
            p, v = o[i], d[i]
            lo, hi = bounds[i][0], bounds[i][1]
            h = s.ray_cast(p, v, x, lo, hi)
            g = tree.ray_cast(p, v, x, lo, hi)
            y[i, 0] = ti.cast(h.face, ti.f32)
            y[i, 1] = ti.cast(g.face, ti.f32)
            y[i, 2] = ti.cast(s.occluded(p, v, x, lo, hi), ti.f32)
            y[i, 3] = ti.cast(tree.occluded(p, v, x, lo, hi), ti.f32)
            ok, t, w, front, _, _ = _geo_ray_dispatch(p, v, x[0], x[1], x[2], lo, hi, ti.static(s._policy))
            y[i, 4] = ti.cast(ok, ti.f32)
            y[i, 5] = t
            y[i, 6] = ti.cast(tree._bound(1, p, v, lo, True) <= hi, ti.f32)
            y[i, 7] = ti.cast(tree._bound(3, p, v, lo, True) <= hi and tree._bound(6, p, v, lo, True) <= hi, ti.f32)
            y[i, 8] = h.t
            y[i, 9] = g.t
            y[i, 10] = w[1] + ti.cast(front, ti.f32)
            y[i, 11] = ti.cast(g.front_facing, ti.f32)

    rows = {"affine_primitive": affine_probe(n)}

    def run(key, t, o, d, limits, order, other=None):
        tri = t[list(order)]
        second = tri if other is None else other[list(order)]
        x.from_numpy(np.vstack((tri, second, [[4, 4, 4]])).astype(np.float32))
        tree.refit(x)
        want, depth = exact(tri, o, d, limits)
        # For the two-depth fixture both true depths round to the same t.
        if other is not None:
            valid, z = exact(second, o, d, limits)
            assert want.all() and valid.all() and (depth != z).all()
            np.testing.assert_array_equal(depth.astype(np.float32), z.astype(np.float32))
        out = ti.ndarray(ti.f32, shape=(len(o), 12))
        query(arrays(o), arrays(d), arrays(limits), out)
        y = out.to_numpy()
        a, b, c = tri.astype(float)
        facing = d @ np.cross(b - a, c - a) < 0
        masks = dict(
            root=want & (y[:, 6] == 0),
            internal=want & (y[:, 6] > 0) & (y[:, 7] == 0),
            leaf=(y[:, 4] > 0) != want,
            scan=(y[:, 0] >= 0) != want,
            bvh=(y[:, 1] >= 0) != want,
            scan_shadow=(y[:, 2] > 0) != want,
            bvh_shadow=(y[:, 3] > 0) != want,
            source=(want & ((y[:, 0] == 1) | (y[:, 1] == 1))),
            facing=want & ((y[:, 11] > 0) != facing),
            rounded=want & (y[:, 5] != depth.astype(np.float32)),
            depth_disagreement=want & (y[:, 8] != y[:, 9]),
        )
        row = rows.setdefault(key, dict(count=0))
        row["count"] += len(o)
        for label, mask in masks.items():
            row[label] = row.get(label, 0) + int(mask.sum())

    for name, (tt, pp, dd) in endpoint_families(n):
        for j in range(1 if name.startswith("shift") else min(sample, n)):
            sl = slice(None) if name.startswith("shift") else slice(j, j + 1)
            p, d = pp[sl], dd[sl]
            origin = np.concatenate([adjacent(p, z) for z in (0, -1, 1)])
            limits = np.repeat(np.array(INTERVALS, np.float32), len(origin), axis=0)
            for order in ORDERS:
                run(name, tt[j], np.tile(origin, (4, 1)), np.tile(d, (12, 1)), limits, order)
        print(name, rows[name], flush=True)
    mats, dirs = affine(sample)
    for tri, d in zip(mats, dirs):
        targets = np.array([-0.75, 1.5], np.float32)
        p = tri[0] / 4 + tri[1] / 4 + tri[2] / 2
        o = p - targets[:, None] * d
        for order in ORDERS:
            run(
                "affine",
                tri,
                np.concatenate([adjacent(o, j) for j in (0, 1, -1)]),
                np.tile(d, (6, 1)),
                np.tile(targets[:, None], (3, 2)),
                order,
            )
    t = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    p = np.array([[0.25, 0.25, 1]], np.float32)
    v = np.array([[0.0, 0.0, -1.0]], np.float32)
    for order in ORDERS:
        run("depth_tie", t, p, v, np.array([[0.0, 2.0]], np.float32), order, t + [0.0, 0.0, 2.0**-26])
        run(
            "near_parallel",
            t,
            np.array([[0.0, 0.25, 2**-23]], np.float32),
            np.array([[0.25, 0.0, -(2**-23)]], np.float32),
            np.array([[1.0, 1.0]], np.float32),
            order,
        )
    print("affine", rows["affine"], flush=True)
    return rows


if __name__ == "__main__":
    sweep(public)
