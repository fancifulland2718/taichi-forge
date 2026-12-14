"""Stage-by-stage device arithmetic on strictly interior, nonparallel rays."""

import argparse
import json
from pathlib import Path

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_test as _geo_ray_test

from benchmarks.geometry_ray_boundary import INTERVALS, adjacent, arrays, endpoint_families, exact


def identity(arch):
    prog = ti.lang.impl.get_runtime().prog
    caps = prog.get_device_caps()
    return dict(
        arch=str(ti.cfg.arch),
        device=(
            prog._cuda_device_identity()
            if arch == ti.cuda
            else (
                json.loads(prog._vulkan_runtime_diagnostics()["device_json"])["device_name"]
                if arch == ti.vulkan
                else "x64"
            )
        ),
        capabilities={k: caps.get(k) for k in ("spirv_has_float64", "spirv_has_int64")},
        data64=ti.lang.misc.is_extension_supported(arch, ti.extension.data64),
    )


def baseline(n):
    vec = ti.types.ndarray(ti.math.vec3, 1)
    names = ["r4", "division", "dot", "input", "cast_back", "residual"]
    out = ti.ndarray(ti.i32, shape=(n, len(names) + 3))

    @ti.kernel
    def probe(
        x: ti.types.ndarray(ti.math.vec3, 2),
        origin: vec,
        direction: vec,
        lo: ti.f32,
        hi: ti.f32,
        result: ti.types.ndarray(ti.i32, 2),
    ):
        for i in range(origin.shape[0]):
            a, b, c = x[i, 0], x[i, 1], x[i, 2]
            o, d = origin[i], direction[i]
            hit, depth, weights, front, risk, refined = _geo_ray_test(o, d, a, b, c, lo, hi)
            e, f, r = b - a, c - a, a - o
            normal = e.cross(f)
            division = ti.cast(normal.dot(r), ti.f64) / ti.cast(normal.dot(d), ti.f64)
            wide = ti.cast(normal, ti.f64)
            vd = ti.cast(d, ti.f64)
            dot = wide.dot(ti.cast(r, ti.f64)) / wide.dot(vd)
            va = ti.cast(a, ti.f64)
            full = (ti.cast(b, ti.f64) - va).cross(ti.cast(c, ti.f64) - va)
            delta = va - ti.cast(o, ti.f64)
            den = full.dot(vd)
            t = full.dot(delta) / den
            rounded = ti.cast(t, ti.f32)
            left = full.dot(delta - ti.cast(lo, ti.f64) * vd)
            right = full.dot(delta - ti.cast(hi, ti.f64) * vd)
            result[i, 0] = ti.cast(hit, ti.i32)
            result[i, 1] = ti.cast(lo <= division and division <= hi, ti.i32)
            result[i, 2] = ti.cast(lo <= dot and dot <= hi, ti.i32)
            result[i, 3] = ti.cast(lo <= t and t <= hi, ti.i32)
            result[i, 4] = ti.cast(lo <= rounded and rounded <= hi, ti.i32)
            result[i, 5] = ti.cast(left * den >= 0.0 and right * den <= 0.0, ti.i32)
            result[i, 6] = ti.cast(risk, ti.i32)
            result[i, 7] = ti.cast(refined, ti.i32)
            # Retain the hit payload for the SPIR-V lowering (round-four boolean probe).
            result[i, 8] = ti.bit_cast(depth + weights.sum() + ti.cast(front, ti.f32), ti.i32)

    rows = {}
    for name, (tri, p, d) in endpoint_families(n):
        x, direction = arrays(tri), arrays(d)
        for step in (0, 1, -1):
            o = adjacent(p, step)
            origin = arrays(o)
            for lo, hi in INTERVALS:
                truth, _ = exact(tri, o, d, (lo, hi))
                probe(x, origin, direction, lo, hi, out)
                a = out.to_numpy()
                stats = dict(truth=int(truth.sum()), risk=int(a[:, 6].sum()), integer=int(a[:, 7].sum()))
                for j, key in enumerate(names):
                    wrong = np.flatnonzero(truth != a[:, j])
                    stats[key] = dict(
                        miss=int((truth & (a[:, j] == 0)).sum()),
                        extra=int((~truth & (a[:, j] > 0)).sum()),
                        first=int(wrong[0]) if len(wrong) else None,
                    )
                rows[f"{name}/{step}/{lo}{hi}"] = stats
    return rows


def sweep(fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", nargs="+", default=["cpu", "cuda", "vulkan"])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--strict-only", action="store_true")
    args = parser.parse_args()
    records = json.loads(args.output.read_text()) if args.output.exists() else {}
    for name in args.arch:
        for fast in ((False,) if args.strict_only else (True, False)):
            key = name + ("-fast" if fast else "-strict")
            if key in records:
                assert records[key]["n"] == args.n
                continue
            arch = getattr(ti, name)
            ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=fast)
            assert ti.cfg.arch == arch
            device = identity(arch)
            print(key, device, flush=True)
            records[key] = dict(device=device, n=args.n, rows=fn(args.n))
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(records, indent=1) + "\n")
            tmp.replace(args.output)
            ti.reset()


if __name__ == "__main__":
    sweep(baseline)
