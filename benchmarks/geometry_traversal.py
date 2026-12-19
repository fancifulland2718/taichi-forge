"""Counter-only specialization for the same two geometry_segments phases."""

import argparse
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._index.bvh import _BVH as _geo_BVH
from taichi_forge.geometry._queries.triangle import _empty_hit as _geo_empty_hit
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch

from benchmarks.geometry_frame import once, sheet
from benchmarks.geometry_ray_precision import identity


@ti.data_oriented
class CountRay:
    # Reuse real traversal (including pending siblings and early termination).
    _walk = _geo_BVH._walk

    def __init__(self, tree):
        self.tree = tree
        self._n, self._order = tree._n, tree._order
        self.surface = self
        self._policy = tree.surface._policy

    @ti.func
    def _bound(self, node, p, d, lo, ray: ti.template()):
        return self.tree._bound(node, p, d, lo, ray)

    @ti.func
    def _ray_candidate(self, o, d, pos: ti.template(), i, lo, hi, hit):
        ids = self.tree.surface.indices(i)
        _ok, _depth, _weights, _front, risk, integer = _geo_ray_dispatch(
            o,
            d,
            pos[ids[0]],
            pos[ids[1]],
            pos[ids[2]],
            lo,
            hi,
            ti.static(self.tree.surface._policy),
        )
        hit.risk = hit.risk + ti.cast(risk, ti.i32)
        hit.integer = hit.integer + ti.cast(integer, ti.i32)
        return self.tree.surface._ray_candidate(o, d, pos, i, lo, hi, hit)

    @ti.func
    def _consider(self, p, pos: ti.template(), i, hit, with_delta: ti.template() = False):
        return self.tree.surface._consider_mixed(p, pos, i, hit, True, with_delta)

    @ti.func
    def contacts(self, p, pos: ti.template()):
        state = ti.Struct(
            index=-1,
            face=-1,
            distance_squared=ti.cast(ti.math.inf, ti.f64),
            resolved=True,
            weights=ti.math.vec3(0.0),
            point=ti.math.vec3(0.0),
            wide=0,
        )
        hit, nodes, leaves = self._walk(p, pos, state, False, p, 0.0, False, True)
        return ti.math.ivec4(nodes, leaves, hit.wide, 0)

    @ti.func
    def visits(self, o, d, pos: ti.template(), shadow: ti.template()):
        state = ti.Struct(
            index=-1,
            face=-1,
            t=1.0,
            resolved=False,
            front_facing=False,
            weights=ti.math.vec3(0.0),
            risk=0,
            integer=0,
        )
        hit, nodes, leaves = self._walk(o, pos, state, True, d, 0.0, shadow, True)
        return ti.math.ivec4(nodes, leaves, hit.risk, hit.integer)


def inspect_order(nx=256, n=4096, candidate=False):
    flat, faces = sheet(nx, False)
    pos = ti.Vector.ndarray(3, ti.f32, shape=len(flat))
    pos.from_numpy(flat)
    s = ti.Mesh(pos, faces).faces._with_ray_precision("mixed")
    if candidate:
        s = s._with_contact_precision()
        assert s._contact64
    tree = s.build_bvh(pos)
    rest = ti.Vector.field(3, ti.f32, shape=len(flat))
    points = ti.Vector.field(3, ti.f32, shape=n)
    out = ti.Vector.field(4, ti.i32, shape=(3, n))
    probe = CountRay(tree)
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def deform(x: vec, t: ti.i32):
        for i in range(x.shape[0]):
            v = rest[i]
            v.z += 0.002 * t * ti.sin(7 * v.x + 3 * v.y)
            x[i] = v

    @ti.kernel
    def count(x: vec, kind: ti.template()):
        for i in range(n):
            p = points[i]
            if ti.static(kind == 0):
                if ti.static(candidate):
                    out[0, i] = probe.contacts(p, x)
                else:
                    _, nodes, leaves = tree._walk(p, x, _geo_empty_hit(-1.0), False, p, 0.0, False, True)
                    out[0, i] = ti.math.ivec4(nodes, leaves, 0, 0)
            elif ti.static(kind == 1):
                out[1, i] = probe.visits(ti.math.vec3(p.x, p.y, 1.0), ti.math.vec3(0.0, 0.0, -2.0), x, False)
            else:
                out[2, i] = probe.visits(p, ti.math.vec3(0.013, 0.009, 0.6), x, True)

    result = {}
    for mode in ("light", "fold", "reordered"):
        fold = mode != "light"
        rest.from_numpy(sheet(nx, fold)[0])
        rng = np.random.default_rng(802)
        pts = rng.uniform([0.02, 0.02, 0.013], [0.47 if fold else 0.98, 0.48, 0.018], (n, 3)).astype(np.float32)
        points.from_numpy(pts)
        if mode == "reordered":
            deform(pos, 0)
            tree.rebuild(pos, method="device")
            if candidate:
                result["warm_rebuild_ms"] = [once(lambda: tree.rebuild(pos, method="device")) for _ in range(11)]
        for t in range(2):
            deform(pos, t)
            tree.refit(pos)
            for kind in range(3):
                count(pos, kind)
            values = out.to_numpy()
            rows = {}
            for name, a in zip(("contact", "primary", "shadow"), values):
                rows[name] = dict(
                    totals=a.sum(0).tolist(),
                    p99=np.percentile(a, 99, axis=0).tolist(),
                    max=a.max(0).tolist(),
                    wide=int((a[:, 2] - a[:, 3]).sum()),
                )
            result[f"{mode}-{t}"] = rows
            print(mode, t, [v["totals"] for v in rows.values()], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", nargs="+", default=["cuda", "vulkan", "cpu"])
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.output.read_text()) if args.output.exists() else {}
    for name in args.arch:
        if name in data:
            if data[name].get("candidate", False) != args.candidate or data[name].get("strict", False) != args.strict:
                raise ValueError("different measurement configuration")
            continue
        arch = getattr(ti, name)
        ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=not args.strict)
        assert ti.cfg.arch == arch
        data[name] = dict(
            device=identity(arch),
            candidate=args.candidate,
            strict=args.strict,
            counts=inspect_order(candidate=args.candidate),
        )
        args.output.write_text(json.dumps(data, indent=1) + "\n")
        ti.reset()
