"""Closed f32 ray segments checked against integer determinants, including exact ties."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch

TRI = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 2]], np.float32)
INTERVALS = ((0, 2), (0, 1), (1, 2), (1, 1))
ORDERS = list(itertools.permutations(range(3)))


def determinant(a, b, c):
    return sum(a[:, i] * (b[:, j] * c[:, k] - b[:, k] * c[:, j]) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))


def exact(tri, o, d, limits):
    # A common binary scale for the coordinate columns cancels from
    # Cramer's rule. Python integers also cover subnormal f32 inputs.
    tri = np.broadcast_to(tri, (len(o), 3, 3))
    columns = np.concatenate((tri, o[:, None], d[:, None]), axis=1).astype(np.float64)
    _, exp = np.frexp(np.abs(columns[columns != 0]))
    scale = 24 - int(exp.min(initial=0))
    a, b, c, p, v = np.ldexp(columns, scale).astype(object).transpose(1, 0, 2)
    a, b, c, p, v = (np.frompyfunc(int, 1, 1)(z) for z in (a, b, c, p, v))
    e, f, r = b - a, c - a, p - a
    den = determinant(e, f, -v)
    u = determinant(r, f, -v)
    w = determinant(e, r, -v)
    num = determinant(e, f, r)
    sign = np.where(den < 0, -1, 1)
    den, u, w, num = (z * sign for z in (den, u, w, num))
    lower, h = np.broadcast_to(limits, (len(o), 2)).T
    ratios = np.frompyfunc(lambda val: float(val).as_integer_ratio(), 1, 1)

    def endpoint(value):
        pairs = ratios(value)
        return num * np.frompyfunc(lambda pair: pair[1], 1, 1)(pairs) - den * np.frompyfunc(lambda pair: pair[0], 1, 1)(
            pairs
        )

    mask = (den > 0) & (u >= 0) & (w >= 0) & (u + w <= den) & (endpoint(lower) >= 0) & (endpoint(h) <= 0)
    return mask, np.array(num / np.where(den != 0, den, 1), np.float64)


def endpoint_families(n=4096):
    """Interior t=1 before shifting the stored origin by one ULP."""
    i, j = np.indices((64, 64)).reshape(2, -1)[:, :n] + 1
    b, c = np.array([[977, 57, 353], [-53, 907, 633]], float) / 1024
    d = np.column_stack([13 * i, 11 * j, np.full(n, -1025)]) / 1024
    for exponent in (0, 13, 12):
        shift = np.array([2.0**-exponent if exponent else 0.0, 0.0, 0.0])
        tri = np.broadcast_to(np.array([np.zeros(3), b, c]) + shift, (n, 3, 3))
        yield "shift" + str(exponent), quantized(tri, b / 4 + c / 2 - d + shift, d)
    for k in (14, 20):
        rng = np.random.default_rng(20261212)
        u = 1 << (k - 3)
        ranges = ((6, 8), (-1, 1), (2, 6), (-1, 1), (6, 8), (2, 6), (1, 6), (1, 6), (-10, -8))
        b, c, d = np.stack([rng.integers(lo * u, hi * u, 4096)[:n] for lo, hi in ranges], axis=1).reshape(
            n, 3, 3
        ).transpose(1, 0, 2) / (1 << k)
        yield "k" + str(k), quantized(np.stack([np.zeros_like(b), b, c], axis=1), b / 4 + c / 2 - d, d)


def quantized(*columns):
    values = tuple(np.ascontiguousarray(a, np.float32) for a in columns)
    for a, stored in zip(columns, values):
        np.testing.assert_array_equal(stored, a)
    return values


def adjacent(p, step):
    o = p.copy()
    if step:
        o[:, 2] = np.nextafter(o[:, 2], np.float32(step * np.inf))
    return o


def grid():
    i, j = np.indices((64, 64), dtype=np.float32).reshape(2, -1) + 1
    d = np.column_stack((i, j, np.full_like(i, -65))) / 64
    o = TRI[1] / 4 + TRI[2] / 2 - d
    return o, d


def coplanar(seed, count):
    rng = np.random.default_rng(seed)
    v = rng.integers(-990, 991, (count, 2, 3)).astype(np.float32)
    v[0] = [[-450, 396, 447], [813, -875, 527]]
    b, c = (v / 1024).transpose(1, 0, 2)
    a = np.zeros_like(b)
    d = b + c
    o = b / 2 + c / 4 - d
    return np.stack([a, b, c], axis=1), o, d


def arrays(a):
    out = ti.Vector.ndarray(a.shape[-1], ti.f32, shape=a.shape[:-1])
    out.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    return out


def measure(full=True, mode="r4"):
    x = ti.Vector.field(3, ti.f32, shape=3)
    x.from_numpy(TRI)
    s = ti.Mesh(x, [[0, 1, 2], [2, 1, 0]]).faces._with_ray_precision(mode)
    tree = s.build_bvh(x)
    tree._order.from_numpy(np.array([1, 0], np.int32))
    tree.refit(x)
    vec = ti.types.ndarray(ti.math.vec3, 1)
    dst = ti.types.ndarray(ti.f32, 2)

    @ti.kernel
    def evaluate(o: vec, d: vec, out: dst, lo: ti.f32, hi: ti.f32):
        for i in range(o.shape[0]):
            valid, t, _, _, uncertain, refined = _geo_ray_dispatch(
                o[i], d[i], x[0], x[1], x[2], lo, hi, ti.static(s._policy)
            )
            scan = s.ray_cast(o[i], d[i], x, lo, hi)
            bvh = tree.ray_cast(o[i], d[i], x, lo, hi)
            out[i, 0] = ti.cast(valid, ti.f32)
            out[i, 1] = t
            out[i, 5] = ti.cast(uncertain, ti.f32)
            out[i, 6] = ti.cast(refined, ti.f32)
            out[i, 2] = ti.cast(scan.face, ti.f32)
            out[i, 3] = ti.cast(bvh.face, ti.f32)
            out[i, 4] = ti.cast(tree._bound(1, o[i], d[i], lo, True) <= hi, ti.f32)

    @ti.kernel
    def primitives(tri: ti.types.ndarray(ti.math.vec3, 2), o: vec, d: vec, out: dst):
        for i in range(o.shape[0]):
            ok, t, _, _, _, _ = _geo_ray_dispatch(
                o[i], d[i], tri[i, 0], tri[i, 1], tri[i, 2], 0.0, 2.0, ti.static(s._policy)
            )
            out[i, 0] = ti.cast(ok, ti.f32)
            out[i, 1] = t

    o, d = grid()
    out = ti.ndarray(ti.f32, shape=(len(o), 7))
    result = {}
    orders = ORDERS if full else ORDERS[:1]
    for step in (-1, 0, 1):
        p = o.copy()
        if step:
            p[:, 2] = np.nextafter(p[:, 2], np.float32(step * np.inf))
        for factor in ((1.0, -2.0, 0.5) if full else (1.0,)):
            origins, directions = arrays(p), arrays(d * factor)
            for lower, h in INTERVALS:
                lo, hi = sorted([lower / factor, h / factor])
                expected, depth = exact(TRI, p, d * factor, (lo, hi))
                for order in orders:
                    x.from_numpy(TRI[list(order)])
                    tree.refit(x)
                    evaluate(origins, directions, out, lo, hi)
                    y = out.to_numpy()
                    stats = dict(
                        uncertain=int(y[:, 5].sum()),
                        refined=int(y[:, 6].sum()),
                        false_positive=int((~expected & (y[:, 0] > 0)).sum()),
                        miss=int((expected & (y[:, 0] == 0)).sum()),
                        box_miss=int((expected & (y[:, 4] == 0)).sum()),
                        rounded=int((expected & (y[:, 0] > 0) & (y[:, 1] != depth.astype(np.float32))).sum()),
                    )
                    for j, key in ((2, "scan"), (3, "tree")):
                        stats[key + "_wrong"] = int((y[:, j] != np.where(expected, 0, -1)).sum())
                        stats[key + "_tie"] = int((expected & (y[:, j] == 1)).sum())
                    result[f"{step}/{factor}/{lower}{h}/" + "".join(map(str, order))] = stats
    # Independent counting output. Production kernels have no diagnostic atomics.
    rng = np.random.default_rng(418)
    p = rng.uniform([-1, -1, 2.1], [2, 2, 3], o.shape).astype(np.float32)
    v = rng.uniform([-0.2, -0.2, -2], [0.2, 0.2, -1], o.shape).astype(np.float32)
    x.from_numpy(TRI)
    tree.refit(x)
    evaluate(arrays(p), arrays(v), out, 0.0, 8.0)
    y = out.to_numpy()
    ordinary = dict(count=len(o), uncertain=int(y[:, 5].sum()), refined=int(y[:, 6].sum()))
    extra = {}
    for seed in (21, 7107):
        tri, p, v = coplanar(seed, len(o))
        for kind in ("plane", "parallel", "line", "shared"):
            t, r = tri.copy(), p.copy()
            if kind == "parallel":
                r[:, 2] += np.float32(2**-10)
            if kind == "line":
                t[:, 2] = t[:, 1] / 2
            if kind == "shared":
                v = np.tile(np.array([0.25, 0.5, -1], np.float32), (len(o), 1))
                r = t[:, 1] / 2 - v
            truth, _ = exact(t, r, v, (0.0, 2.0))
            primitives(arrays(t), arrays(r), arrays(v), out)
            hit = out.to_numpy()[:, 0] > 0
            extra[kind + str(seed)] = dict(
                expected=int(truth.sum()),
                false_positive=int((~truth & hit).sum()),
                miss=int((truth & ~hit).sum()),
                first=bool(hit[0]),
            )
    return dict(grid=result, other=extra, ordinary=ordinary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mode", choices=["r4", "mixed", "full"], default="r4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for backend in ("cpu", "cuda", "vulkan"):
        for fast in (True, False):
            arch = getattr(ti, backend)
            ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
            assert ti.cfg.arch == arch
            report = measure(not args.quick, args.mode)
            g = report["grid"]
            print(
                backend,
                fast,
                [g[f"0/1.0/{lower}{h}/012"]["miss"] for lower, h in INTERVALS],
                g["1/1.0/01/012"]["false_positive"],
                report["other"]["plane21"],
                flush=True,
            )
            reports[backend + str(fast)] = report
            args.output.write_text(json.dumps(reports, indent=1) + "\n")
            ti.reset()
            for key, row in g.items():
                assert not any(row[k] for k in ("false_positive", "miss", "box_miss", "scan_wrong", "tree_wrong")), (
                    key,
                    row,
                )
            for key, row in report["other"].items():
                assert row["false_positive"] == row["miss"] == 0, (key, row)
